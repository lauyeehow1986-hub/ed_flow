"""
run_stage1_phenotyping_ablation.py
----------------------------------
Leak-free, zero-mock Stage-1 Liquid AI `d1.3-ultra` Clinical/Resource Phenotyping ->
Stage-2 EBM / Survival / Tabular Ablation across:
  1. Pooled CDC NHAMCS 2019-2022 (`exceeds_4hr` + continuous `los_minutes`)
  2. Isfahan 143k EHR (`admitted_from_ed`)

Evaluates 4 cleanly nested feature arms at BOTH `n_train = 800` and Small-N `n_train = 150`
on identical `n_val = 200` / `n_test = 500` stratified splits:
  - Arm A: `Structured_Only`
  - Arm B: `Structured_Plus_Text` (TF-IDF or CatBoost NativeText)
  - Arm C: `Structured_Plus_Phenotypes` (8 continuous Stage-1 d1.3-ultra probabilities, NO raw text)
  - Arm D: `Full_Text_Plus_Phenotypes` (Text + 8 Stage-1 phenotype probabilities)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import math
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from interpret.glassbox import ExplainableBoostingClassifier
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy.stats import norm
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from decision_adapters import DECISION_MODEL_REGISTRY, _load_local_dotenv  # noqa: E402
from run_live_system1_eval import _row_to_isfahan_state, _row_to_nhamcs_state, _stratified_sample  # noqa: E402

_spec_eval = importlib.util.spec_from_file_location("ed_eval_04", _THIS_DIR / "04_evaluate_tripod_ai.py")
assert _spec_eval is not None and _spec_eval.loader is not None
_eval_mod = importlib.util.module_from_spec(_spec_eval)
sys.modules["ed_eval_04"] = _eval_mod
_spec_eval.loader.exec_module(_eval_mod)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.stage1_phenotyping")

PHENO_QS: dict[str, dict[str, str]] = {
    "pheno_advanced_imaging": {
        "type": "noul",
        "instructions": "Based on triage presentation, is this patient likely to require advanced diagnostic imaging (CT, MRI, or ultrasound) in the ED?",
    },
    "pheno_iv_labs_workup": {
        "type": "noul",
        "instructions": "Does this presentation warrant intravenous access, blood laboratory panels, or serial biomarkers (e.g., troponin, lactate, CBC/CMP)?",
    },
    "pheno_specialist_consult": {
        "type": "noul",
        "instructions": "Is this patient likely to require an inpatient specialty consultation (surgery, cardiology, neurology, psychiatry, or orthopedics)?",
    },
    "pheno_cardiopulm_neuro_redflag": {
        "type": "noul",
        "instructions": "Does this triage presentation suggest an acute cardiopulmonary, neurological, hemorrhagic, or sepsis red-flag condition?",
    },
    "pheno_minor_fasttrack": {
        "type": "noul",
        "instructions": "Is this a low-complexity minor complaint (e.g., simple laceration, sprain, rash, insect bite, medication refill) suitable for fast-track discharge?",
    },
    "pheno_behavioral_social_complex": {
        "type": "noul",
        "instructions": "Does this visit involve behavioral health, psychiatric distress, substance intoxication, or complex social/disposition barriers?",
    },
    "pheno_multiorgan_systemic": {
        "type": "noul",
        "instructions": "Does the patient exhibit multi-symptom systemic illness or physiological instability across vital signs and complaint?",
    },
    "pheno_inpatient_level_care": {
        "type": "noul",
        "instructions": "From clinical severity alone (ignoring bed availability), does this patient's presentation typically require hospital-level observation or inpatient care?",
    },
}
PHENO_COLS = list(PHENO_QS.keys())


class ThreadSafePhenotypeCache:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS pheno_cache (req_hash TEXT PRIMARY KEY, response_json TEXT NOT NULL, latency_ms REAL NOT NULL)"
        )
        self._conn.commit()

    def get(self, req_hash: str) -> tuple[dict[str, Any], float] | None:
        with self._lock:
            row = self._conn.execute("SELECT response_json, latency_ms FROM pheno_cache WHERE req_hash = ?", (req_hash,)).fetchone()
        return (json.loads(row[0]), float(row[1])) if row is not None else None

    def put(self, req_hash: str, body: dict[str, Any], latency_ms: float) -> None:
        blob = json.dumps(body, sort_keys=True)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO pheno_cache (req_hash, response_json, latency_ms) VALUES (?, ?, ?)",
                (req_hash, blob, latency_ms),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _clean_json_state(state: dict[str, Any]) -> dict[str, Any]:
    return {k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v) for k, v in state.items()}


def _extract_cohort_phenotypes(
    df_sub: pd.DataFrame,
    cohort_name: str,
    api_key: str,
    base_url: str,
    cache: ThreadSafePhenotypeCache,
    max_workers: int = 6,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    row_fn = _row_to_isfahan_state if cohort_name == "Isfahan_143k" else _row_to_nhamcs_state
    states = [_clean_json_state(row_fn(r)) for r in df_sub.itertuples()]
    hashes = [
        hashlib.sha256(
            json.dumps({"model": "d1.3-ultra", "state": st, "questions": PHENO_QS}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for st in states
    ]

    results: list[dict[str, Any] | None] = [None] * len(states)
    latencies: list[float] = [0.0] * len(states)
    todo_idx: list[int] = []
    for i, h in enumerate(hashes):
        cached = cache.get(h)
        if cached is not None:
            results[i], latencies[i] = cached
        else:
            todo_idx.append(i)

    logger.info("[%s] Phenotype extraction: total=%d, cached=%d, live_api=%d", cohort_name, len(states), len(states) - len(todo_idx), len(todo_idx))
    if todo_idx:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        def _fetch(idx: int) -> tuple[int, dict[str, Any], float]:
            payload = {"model": "d1.3-ultra", "state": states[idx], "questions": PHENO_QS}
            with httpx.Client(timeout=45.0) as client:
                for attempt in range(4):
                    t0 = time.perf_counter()
                    try:
                        resp = client.post(base_url, headers=headers, json=payload)
                        resp.raise_for_status()
                        return idx, resp.json(), (time.perf_counter() - t0) * 1000.0
                    except httpx.HTTPStatusError as exc:
                        st_code = exc.response.status_code if exc.response is not None else 0
                        if attempt == 3 or (st_code != 429 and st_code < 500):
                            raise
                        time.sleep(1.5 * (attempt + 1))
                    except (httpx.TimeoutException, httpx.TransportError):
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * (attempt + 1))
            raise RuntimeError("Unreachable retry fallthrough")

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch, i) for i in todo_idx]
            done = 0
            for fut in as_completed(futs):
                i, body, lat = fut.result()
                cache.put(hashes[i], body, lat)
                results[i] = body
                latencies[i] = lat
                done += 1
                if done % 150 == 0 or done == len(todo_idx):
                    logger.info("[%s] Live d1.3-ultra phenotyping progress: %d/%d", cohort_name, done, len(todo_idx))

    pheno_rows: list[dict[str, float]] = []
    tot_tokens, tot_cost = 0, 0.0
    for body in results:
        assert body is not None
        ans = body.get("answers", {})
        pheno_rows.append({k: float(ans.get(k, {}).get("noul", 0.5)) for k in PHENO_COLS})
        u = body.get("usage") or {}
        tot_tokens += int(u.get("input_tokens", 0) or 0)
        tot_cost += float(u.get("cost", 0.0) or 0.0)

    p_df = pd.DataFrame(pheno_rows, index=df_sub.index)
    out_df = pd.concat([df_sub.reset_index(drop=True), p_df.reset_index(drop=True)], axis=1)
    telemetry = {
        "n_visits": len(states),
        "input_tokens": tot_tokens,
        "cost_usd": round(tot_cost, 6),
        "mean_latency_ms": round(float(np.mean(latencies)), 1),
    }
    return out_df, telemetry


def _platt_calibrate(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    eps = 1e-6
    pv = np.clip(np.asarray(p_val, dtype=float), eps, 1.0 - eps)
    pt = np.clip(np.asarray(p_test, dtype=float), eps, 1.0 - eps)
    lv = np.log(pv / (1.0 - pv)).reshape(-1, 1)
    lt = np.log(pt / (1.0 - pt)).reshape(-1, 1)
    cal = LogisticRegression(C=1e4, max_iter=500).fit(lv, y_val.astype(int))
    return cal.predict_proba(lt)[:, 1]


def _score_binary(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=float), 1e-5, 1.0 - 1e-5)
    acc = float(accuracy_score(y_true, p >= 0.5))
    brier = float(brier_score_loss(y_true, p))
    return {
        "auroc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(brier, 4),
        "ece_15bin": round(float(_eval_mod.compute_ece(y_true, p, n_bins=15)), 4),
        "aa_decision_score": round(float(50.0 * (1.0 + acc - brier)), 2),
    }


def _add_isfahan_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hr = out["heartrate"].fillna(82.0).to_numpy(dtype=float)
    sbp = out["sbp"].fillna(120.0).to_numpy(dtype=float)
    dbp = out["dbp"].fillna(75.0).to_numpy(dtype=float)
    out["shock_index"] = hr / np.clip(sbp, 40.0, 260.0)
    out["modified_shock_index"] = hr / np.clip((sbp + 2.0 * dbp) / 3.0, 30.0, 200.0)
    out["pulse_pressure"] = sbp - dbp
    return out


def _build_matrices(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    imp = SimpleImputer(strategy="median")
    X_num_tr = imp.fit_transform(tr[num_cols])
    X_num_va = imp.transform(va[num_cols])
    X_num_te = imp.transform(te[num_cols])
    sc = StandardScaler()
    X_num_tr = sc.fit_transform(X_num_tr)
    X_num_va = sc.transform(X_num_va)
    X_num_te = sc.transform(X_num_te)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    tr_cat = tr[cat_cols].fillna("UNKNOWN").astype(str)
    va_cat = va[cat_cols].fillna("UNKNOWN").astype(str)
    te_cat = te[cat_cols].fillna("UNKNOWN").astype(str)
    X_cat_tr = ohe.fit_transform(tr_cat)
    X_cat_va = ohe.transform(va_cat)
    X_cat_te = ohe.transform(te_cat)
    cat_names = [f"cat_{c}" for c in ohe.get_feature_names_out(cat_cols)]

    X_base_tr = np.hstack([X_num_tr, X_cat_tr])
    X_base_va = np.hstack([X_num_va, X_cat_va])
    X_base_te = np.hstack([X_num_te, X_cat_te])
    base_names = list(num_cols) + cat_names

    vec = TfidfVectorizer(max_features=200, ngram_range=(1, 2))
    T_tr = vec.fit_transform(tr["chiefcomplaint"].fillna("").astype(str)).toarray()
    T_va = vec.transform(va["chiefcomplaint"].fillna("").astype(str)).toarray()
    T_te = vec.transform(te["chiefcomplaint"].fillna("").astype(str)).toarray()
    tfidf_names = [f"tfidf_{i}" for i in range(T_tr.shape[1])]

    n_svd = min(12, max(2, T_tr.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_svd, random_state=seed)
    S_tr = svd.fit_transform(T_tr)
    S_va = svd.transform(T_va)
    S_te = svd.transform(T_te)
    svd_names = [f"svd_text_{i}" for i in range(S_tr.shape[1])]

    P_tr = tr[PHENO_COLS].to_numpy(dtype=float)
    P_va = va[PHENO_COLS].to_numpy(dtype=float)
    P_te = te[PHENO_COLS].to_numpy(dtype=float)

    return {
        "ArmA_Structured": (X_base_tr, X_base_va, X_base_te, base_names),
        "ArmB_Struct_Text": (np.hstack([X_base_tr, T_tr]), np.hstack([X_base_va, T_va]), np.hstack([X_base_te, T_te]), base_names + tfidf_names),
        "ArmB_Struct_SVDText": (np.hstack([X_base_tr, S_tr]), np.hstack([X_base_va, S_va]), np.hstack([X_base_te, S_te]), base_names + svd_names),
        "ArmC_Struct_Phenotypes": (np.hstack([X_base_tr, P_tr]), np.hstack([X_base_va, P_va]), np.hstack([X_base_te, P_te]), base_names + PHENO_COLS),
        "ArmD_Full_Text_Pheno": (np.hstack([X_base_tr, T_tr, P_tr]), np.hstack([X_base_va, T_va, P_va]), np.hstack([X_base_te, T_te, P_te]), base_names + tfidf_names + PHENO_COLS),
        "ArmD_Full_SVDText_Pheno": (np.hstack([X_base_tr, S_tr, P_tr]), np.hstack([X_base_va, S_va, P_va]), np.hstack([X_base_te, S_te, P_te]), base_names + svd_names + PHENO_COLS),
    }


def _run_tabpfn4_api_arms(cohort_name, regime_label, mats, y_tr, y_va, y_te, seed) -> list[dict[str, Any]]:
    """TabPFN v4 API (tabpfn-client v4_default) on identical Arm A / Arm C matrices, val-only Platt scaling."""
    import time

    import tabpfn_client  # type: ignore[import-untyped]

    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TABPFN_TOKEN is required in environment or .env")
    tabpfn_client.set_access_token(token)
    rows: list[dict[str, Any]] = []
    for arm in ("ArmA_Structured", "ArmC_Struct_Phenotypes"):
        Xtr, Xva, Xte, _ = mats[arm]
        t0 = time.perf_counter()
        clf = tabpfn_client.TabPFNClassifier(model_path="v4_default", n_estimators=4, ignore_pretraining_limits=True, random_state=seed)
        clf.fit(Xtr, y_tr)
        p_va = clf.predict_proba(Xva)[:, 1]
        p_te_raw = clf.predict_proba(Xte)[:, 1]
        sec = time.perf_counter() - t0
        p_te = _platt_calibrate(p_va, y_va, p_te_raw)
        row = {"cohort": cohort_name, "regime": regime_label, "model": "TabPFN4_API", "arm": arm, **_score_binary(y_te, p_te), "mae_los_min": None, "c_index": None, "seconds": round(sec, 2)}
        rows.append(row)
        logger.info("[%s | %s | TabPFN4_API | %s] AUROC=%.4f Brier=%.4f ECE=%.4f (%.1fs)", cohort_name, regime_label, arm, row["auroc"], row["brier"], row["ece_15bin"], sec)
    return rows


def _run_cohort_regime(
    cohort_name: str,
    regime_label: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    is_los_cohort: bool,
    seed: int = 42,
    tabpfn4_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    num_cols_eff = [c for c in num_cols if tr_df[c].notna().any()]
    mats = _build_matrices(tr_df, va_df, te_df, num_cols_eff, cat_cols, seed=seed)
    y_tr = tr_df[target_col].to_numpy(dtype=int)
    y_va = va_df[target_col].to_numpy(dtype=int)
    y_te = te_df[target_col].to_numpy(dtype=int)

    if tabpfn4_only:
        return _run_tabpfn4_api_arms(cohort_name, regime_label, mats, y_tr, y_va, y_te, seed), [], []

    rows: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []
    ebm_top_features: list[dict[str, Any]] = []
    probs_by_model_arm: dict[str, dict[str, np.ndarray]] = {}
    los_pred_by_arm: dict[str, np.ndarray] = {}

    arms_std = ["ArmA_Structured", "ArmB_Struct_Text", "ArmC_Struct_Phenotypes", "ArmD_Full_Text_Pheno"]

    # 1. EBM_GlassBox
    probs_by_model_arm["EBM_GlassBox"] = {}
    for arm in arms_std:
        Xtr, Xva, Xte, fnames = mats[arm]
        ebm = ExplainableBoostingClassifier(feature_names=fnames, random_state=seed, max_bins=128, interactions=6, n_jobs=-1)
        ebm.fit(Xtr, y_tr)
        p_te = _platt_calibrate(ebm.predict_proba(Xva)[:, 1], y_va, ebm.predict_proba(Xte)[:, 1])
        probs_by_model_arm["EBM_GlassBox"][arm] = p_te
        rows.append({"cohort": cohort_name, "regime": regime_label, "model": "EBM_GlassBox", "arm": arm, **_score_binary(y_te, p_te), "mae_los_min": None, "c_index": None})
        if arm == "ArmC_Struct_Phenotypes" and regime_label == "Full_800":
            exp = ebm.explain_global().data()
            pairs = sorted(zip(exp["names"], exp["scores"]), key=lambda x: -float(x[1]))[:12]
            ebm_top_features = [
                {"feature": str(n), "importance": round(float(s), 4), "is_phenotype": str(n) in PHENO_COLS}
                for n, s in pairs
            ]

    # 2. LightGBM
    probs_by_model_arm["LightGBM"] = {}
    for arm in arms_std:
        Xtr, Xva, Xte, _ = mats[arm]
        clf = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, min_child_samples=max(8, len(tr_df) // 40), random_state=seed, n_jobs=-1, verbose=-1)
        clf.fit(Xtr, y_tr)
        p_te = _platt_calibrate(clf.predict_proba(Xva)[:, 1], y_va, clf.predict_proba(Xte)[:, 1])
        probs_by_model_arm["LightGBM"][arm] = p_te
        rows.append({"cohort": cohort_name, "regime": regime_label, "model": "LightGBM", "arm": arm, **_score_binary(y_te, p_te), "mae_los_min": None, "c_index": None})

    # 3. CatBoost_NativeText (Native text on Arms B & D, Phenotypes on Arms C & D)
    probs_by_model_arm["CatBoost_NativeText"] = {}
    cb_raw_cols = num_cols_eff + cat_cols
    for arm in arms_std:
        use_text = arm in ("ArmB_Struct_Text", "ArmD_Full_Text_Pheno")
        use_pheno = arm in ("ArmC_Struct_Phenotypes", "ArmD_Full_Text_Pheno")
        cols_here = list(cb_raw_cols) + (PHENO_COLS if use_pheno else []) + (["chiefcomplaint"] if use_text else [])
        tr_c, va_c, te_c = tr_df[cols_here].copy(), va_df[cols_here].copy(), te_df[cols_here].copy()
        for f in (tr_c, va_c, te_c):
            for cc in cat_cols:
                f[cc] = f[cc].fillna("UNKNOWN").astype(str)
            if use_text:
                f["chiefcomplaint"] = f["chiefcomplaint"].fillna("none").astype(str).replace("", "none")
        tf = ["chiefcomplaint"] if use_text else None
        cb = CatBoostClassifier(iterations=350, learning_rate=0.06, depth=5, random_seed=seed, verbose=False, early_stopping_rounds=40)
        cb.fit(Pool(tr_c, y_tr, cat_features=cat_cols, text_features=tf), eval_set=Pool(va_c, y_va, cat_features=cat_cols, text_features=tf))
        p_te = _platt_calibrate(
            cb.predict_proba(Pool(va_c, cat_features=cat_cols, text_features=tf))[:, 1],
            y_va,
            cb.predict_proba(Pool(te_c, cat_features=cat_cols, text_features=tf))[:, 1],
        )
        probs_by_model_arm["CatBoost_NativeText"][arm] = p_te
        rows.append({"cohort": cohort_name, "regime": regime_label, "model": "CatBoost_NativeText", "arm": arm, **_score_binary(y_te, p_te), "mae_los_min": None, "c_index": None})

    # 4. TabICL_v2 (Arms A vs C on GPU)
    try:
        from tabicl import TabICLClassifier
        import torch

        probs_by_model_arm["TabICL_v2"] = {}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for arm in ("ArmA_Structured", "ArmC_Struct_Phenotypes"):
            Xtr, Xva, Xte, _ = mats[arm]
            icl = TabICLClassifier(n_estimators=4, device=dev, use_amp="auto", batch_size=2, random_state=seed)
            icl.fit(Xtr, y_tr)
            p_te = _platt_calibrate(icl.predict_proba(Xva)[:, 1], y_va, icl.predict_proba(Xte)[:, 1])
            probs_by_model_arm["TabICL_v2"][arm] = p_te
            rows.append({"cohort": cohort_name, "regime": regime_label, "model": "TabICL_v2", "arm": arm, **_score_binary(y_te, p_te), "mae_los_min": None, "c_index": None})
            del icl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception as exc:
        logger.warning("[%s | %s] TabICL_v2 skipped: %s", cohort_name, regime_label, exc)

    # 5. Survival models on Pooled NHAMCS (XGBoost_AFT + CoxPH_Survival)
    if is_los_cohort:
        y_los_tr = np.clip(tr_df["los_minutes"].to_numpy(dtype=float), 1.0, 2880.0)
        y_los_te = te_df["los_minutes"].to_numpy(dtype=float)
        ev_tr = (tr_df["competing_risk_dispo"].astype(str) != "RENEGED").to_numpy()
        ev_te = (te_df["competing_risk_dispo"].astype(str) != "RENEGED").to_numpy().astype(int)

        probs_by_model_arm["XGBoost_AFT"] = {}
        for arm in arms_std:
            Xtr, Xva, Xte, _ = mats[arm]
            dtr = xgb.DMatrix(Xtr)
            dtr.set_float_info("label_lower_bound", y_los_tr)
            dtr.set_float_info("label_upper_bound", np.where(~ev_tr, np.inf, y_los_tr))
            aft = xgb.train(
                {"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 0.8, "learning_rate": 0.05, "max_depth": 4, "seed": seed, "verbosity": 0},
                dtr,
                num_boost_round=180,
            )
            los_va = np.clip(aft.predict(xgb.DMatrix(Xva)), 10.0, 2000.0)
            los_te = np.clip(aft.predict(xgb.DMatrix(Xte)), 10.0, 2000.0)
            p_va_raw = np.clip(1.0 - norm.cdf((np.log(240.0) - np.log(los_va)) / 0.8), 0.001, 0.999)
            p_te_raw = np.clip(1.0 - norm.cdf((np.log(240.0) - np.log(los_te)) / 0.8), 0.001, 0.999)
            p_te = _platt_calibrate(p_va_raw, y_va, p_te_raw)
            probs_by_model_arm["XGBoost_AFT"][arm] = p_te
            los_pred_by_arm[arm] = los_te
            rows.append({
                "cohort": cohort_name, "regime": regime_label, "model": "XGBoost_AFT", "arm": arm,
                **_score_binary(y_te, p_te),
                "mae_los_min": round(float(mean_absolute_error(y_los_te, los_te)), 2),
                "rmse_los_min": round(float(root_mean_squared_error(y_los_te, los_te)), 2),
                "c_index": round(float(concordance_index(y_los_te, los_te, ev_te)), 4),
            })

        probs_by_model_arm["CoxPH_Survival"] = {}
        cox_arms = {
            "ArmA_Structured": "ArmA_Structured",
            "ArmB_Struct_Text": "ArmB_Struct_SVDText",
            "ArmC_Struct_Phenotypes": "ArmC_Struct_Phenotypes",
            "ArmD_Full_Text_Pheno": "ArmD_Full_SVDText_Pheno",
        }
        for arm_out, arm_mat in cox_arms.items():
            Xtr, Xva, Xte, fnames = mats[arm_mat]
            keep = np.std(Xtr, axis=0) > 1e-6
            k_names = [fnames[i] for i in range(len(fnames)) if keep[i]]
            c_tr = pd.DataFrame(Xtr[:, keep], columns=k_names).assign(duration=y_los_tr, event=ev_tr.astype(int))
            c_va = pd.DataFrame(Xva[:, keep], columns=k_names)
            c_te = pd.DataFrame(Xte[:, keep], columns=k_names)
            cph = CoxPHFitter(penalizer=0.25).fit(c_tr, duration_col="duration", event_col="event")
            p_va_raw = np.clip(cph.predict_survival_function(c_va, times=[240.0]).iloc[0].to_numpy(), 0.001, 0.999)
            p_te_raw = np.clip(cph.predict_survival_function(c_te, times=[240.0]).iloc[0].to_numpy(), 0.001, 0.999)
            exp_los = np.clip(cph.predict_expectation(c_te).to_numpy(), 10.0, 2000.0)
            p_te = _platt_calibrate(p_va_raw, y_va, p_te_raw)
            probs_by_model_arm["CoxPH_Survival"][arm_out] = p_te
            rows.append({
                "cohort": cohort_name, "regime": regime_label, "model": "CoxPH_Survival", "arm": arm_out,
                **_score_binary(y_te, p_te),
                "mae_los_min": round(float(mean_absolute_error(y_los_te, exp_los)), 2),
                "c_index": round(float(concordance_index(y_los_te, exp_los, ev_te)), 4),
            })

    # Statistical paired tests
    for m_name, pmap in probs_by_model_arm.items():
        for pair_label, a_arm, b_arm, nested in [
            ("ArmC_vs_ArmA", "ArmA_Structured", "ArmC_Struct_Phenotypes", True),
            ("ArmC_vs_ArmB", "ArmB_Struct_Text", "ArmC_Struct_Phenotypes", False),
            ("ArmD_vs_ArmB", "ArmB_Struct_Text", "ArmD_Full_Text_Pheno", True),
        ]:
            if a_arm not in pmap or b_arm not in pmap:
                continue
            dl = _eval_mod.delong_roc_test_non_nested(y_te, pmap[a_arm], pmap[b_arm])
            lrt = _eval_mod.nested_lrt_and_wald_test(y_te, pmap[a_arm], pmap[b_arm]) if nested else None
            dm = (
                _eval_mod.modified_diebold_mariano_test(
                    te_df["los_minutes"].to_numpy(dtype=float),
                    los_pred_by_arm[a_arm],
                    los_pred_by_arm[b_arm],
                    loss="mse",
                )
                if m_name == "XGBoost_AFT" and a_arm in los_pred_by_arm and b_arm in los_pred_by_arm
                else None
            )
            tests.append({
                "cohort": cohort_name,
                "regime": regime_label,
                "model": m_name,
                "comparison": pair_label,
                "auc_base": dl["auc_a"],
                "auc_new": dl["auc_b"],
                "delta_auc": dl["diff_b_minus_a"],
                "delong_p": dl["p_value"],
                "lrt_p": lrt.get("lrt_p_value") if lrt else None,
                "dm_p": dm.get("p_value") if dm else None,
            })

    return rows, tests, ebm_top_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 Liquid d1.3-ultra Phenotyping -> Stage-2 EBM/Survival/Tabular Ablation")
    parser.add_argument("--output-dir", type=str, default="artifacts/stage1_phenotyping_ablation")
    parser.add_argument("--n-train-full", type=int, default=800)
    parser.add_argument("--n-train-small", type=int, default=150)
    parser.add_argument("--n-val", type=int, default=200)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tabpfn4-only", action="store_true", help="Run only TabPFN v4 API on Arm A/C using cached phenotypes (no new Stage-1 cost)")
    parser.add_argument("--cache-path", type=str, default=None, help="Phenotype SQLite cache path (default: <output-dir>/phenotype_cache.sqlite)")
    args = parser.parse_args()

    _load_local_dotenv()
    api_key = os.environ.get("LIQUID_API_KEY", "")
    if not api_key:
        raise RuntimeError("LIQUID_API_KEY is required in environment or .env")
    base_url = DECISION_MODEL_REGISTRY["liquid-d1.3-ultra"].default_base_url

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ThreadSafePhenotypeCache(Path(args.cache_path) if args.cache_path else out_dir / "phenotype_cache.sqlite")

    try:
        # ---- Cohort 1: Pooled CDC NHAMCS 2019-2022 ----
        nh_df = pd.read_parquet("data/processed/nhamcs_2019_2022_pooled/nhamcs_pooled_benchmark_features.parquet")
        nh_df["queue_length_t0"] = 0.0
        nh_tr_full = _stratified_sample(nh_df[nh_df["split"] == "train"].reset_index(drop=True), "exceeds_4hr", args.n_train_full, seed=args.seed)
        nh_va = _stratified_sample(nh_df[nh_df["split"] == "val"].reset_index(drop=True), "exceeds_4hr", args.n_val, seed=args.seed)
        nh_te = _stratified_sample(nh_df[nh_df["split"] == "test"].reset_index(drop=True), "exceeds_4hr", args.n_test, seed=args.seed)
        nh_tr_full["_role"], nh_va["_role"], nh_te["_role"] = "train", "val", "test"
        nh_all, nh_tel = _extract_cohort_phenotypes(pd.concat([nh_tr_full, nh_va, nh_te], ignore_index=True), "Pooled_NHAMCS_63k", api_key, base_url, cache, args.max_workers)
        nh_tr_p = nh_all[nh_all["_role"] == "train"].reset_index(drop=True)
        nh_va_p = nh_all[nh_all["_role"] == "val"].reset_index(drop=True)
        nh_te_p = nh_all[nh_all["_role"] == "test"].reset_index(drop=True)
        nh_tr_small = _stratified_sample(nh_tr_p, "exceeds_4hr", args.n_train_small, seed=args.seed)

        # ---- Cohort 2: Isfahan 143k EHR ----
        isf_df = _add_isfahan_features(pd.read_parquet("data/processed/isfahan_143k_ed/isfahan_143k_benchmark_features.parquet"))
        isf_tr_full = _stratified_sample(isf_df[isf_df["split"] == "train"].reset_index(drop=True), "admitted_from_ed", args.n_train_full, seed=args.seed)
        isf_va = _stratified_sample(isf_df[isf_df["split"] == "val"].reset_index(drop=True), "admitted_from_ed", args.n_val, seed=args.seed)
        isf_te = _stratified_sample(isf_df[isf_df["split"] == "test"].reset_index(drop=True), "admitted_from_ed", args.n_test, seed=args.seed)
        isf_tr_full["_role"], isf_va["_role"], isf_te["_role"] = "train", "val", "test"
        isf_all, isf_tel = _extract_cohort_phenotypes(pd.concat([isf_tr_full, isf_va, isf_te], ignore_index=True), "Isfahan_143k", api_key, base_url, cache, args.max_workers)
        isf_tr_p = isf_all[isf_all["_role"] == "train"].reset_index(drop=True)
        isf_va_p = isf_all[isf_all["_role"] == "val"].reset_index(drop=True)
        isf_te_p = isf_all[isf_all["_role"] == "test"].reset_index(drop=True)
        isf_tr_small = _stratified_sample(isf_tr_p, "admitted_from_ed", args.n_train_small, seed=args.seed)

        nh_num = ["acuity", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_numeric", "arrival_hour", "arrival_dow", "diurnal_volume"]
        nh_cat = ["gender", "arrival_transport"]
        isf_num = ["acuity", "age_years", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_numeric", "critical_status", "need_fast_execute", "stupor_status", "arrival_hour", "diurnal_volume", "shock_index", "modified_shock_index", "pulse_pressure"]
        isf_cat = ["gender", "arrival_transport"]

        all_rows, all_tests = [], []
        ebm_imp: dict[str, list[dict[str, Any]]] = {}

        if args.tabpfn4_only:
            for cohort, reg_lbl, tr_sub, va_p, te_p, tgt, nc, cc in [
                ("Pooled_NHAMCS_63k", "Full_800", nh_tr_p, nh_va_p, nh_te_p, "exceeds_4hr", nh_num, nh_cat),
                ("Pooled_NHAMCS_63k", "SmallN_150", nh_tr_small, nh_va_p, nh_te_p, "exceeds_4hr", nh_num, nh_cat),
                ("Isfahan_143k", "Full_800", isf_tr_p, isf_va_p, isf_te_p, "admitted_from_ed", isf_num, isf_cat),
                ("Isfahan_143k", "SmallN_150", isf_tr_small, isf_va_p, isf_te_p, "admitted_from_ed", isf_num, isf_cat),
            ]:
                r, _, _ = _run_cohort_regime(cohort, reg_lbl, tr_sub, va_p, te_p, tgt, nc, cc, False, args.seed, tabpfn4_only=True)
                all_rows.extend(r)
            pd.DataFrame(all_rows).to_csv(out_dir / "tabpfn4_api_n800_calibration.csv", index=False)
            (out_dir / "tabpfn4_api_n800_calibration.json").write_text(json.dumps({"status": "ok", "model": "TabPFN4_API v4_default", "seed": args.seed, "rows": all_rows}, indent=2), encoding="utf-8")
            logger.info("TabPFN4_API n=800/150 calibration run complete (%d rows)", len(all_rows))
            return

        for reg_lbl, tr_sub in [("Full_800", nh_tr_p), ("SmallN_150", nh_tr_small)]:
            r, t, imp = _run_cohort_regime("Pooled_NHAMCS_63k", reg_lbl, tr_sub, nh_va_p, nh_te_p, "exceeds_4hr", nh_num, nh_cat, True, args.seed)
            all_rows.extend(r)
            all_tests.extend(t)
            if imp:
                ebm_imp["Pooled_NHAMCS_63k"] = imp

        for reg_lbl, tr_sub in [("Full_800", isf_tr_p), ("SmallN_150", isf_tr_small)]:
            r, t, imp = _run_cohort_regime("Isfahan_143k", reg_lbl, tr_sub, isf_va_p, isf_te_p, "admitted_from_ed", isf_num, isf_cat, False, args.seed)
            all_rows.extend(r)
            all_tests.extend(t)
            if imp:
                ebm_imp["Isfahan_143k"] = imp

        df_out = pd.DataFrame(all_rows)
        df_out.to_csv(out_dir / "phenotyping_ablation_leaderboard.csv", index=False)
        summary = {
            "status": "ok",
            "stage1_model": "liquid-d1.3-ultra",
            "phenotypes": PHENO_COLS,
            "seed": args.seed,
            "splits": {"n_train_full": args.n_train_full, "n_train_small": args.n_train_small, "n_val": args.n_val, "n_test": args.n_test},
            "stage1_usage": {"Pooled_NHAMCS_63k": nh_tel, "Isfahan_143k": isf_tel},
            "leaderboard": df_out.replace({np.nan: None}).to_dict(orient="records"),
            "statistical_tests": all_tests,
            "ebm_arm_c_top_features": ebm_imp,
        }
        (out_dir / "phenotyping_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Stage-1 Phenotyping -> Stage-2 Ablation complete (%d rows, %d statistical comparisons)", len(all_rows), len(all_tests))
    finally:
        cache.close()


if __name__ == "__main__":
    main()
