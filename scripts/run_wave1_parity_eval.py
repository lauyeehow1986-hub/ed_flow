"""
run_wave1_parity_eval.py
------------------------
Wave 1 Modern Tabular, Glass-Box & Time-Series Foundation Model Parity Suite:
  Track A / Clinical Risk (all on identical leak-free splits + val-only Platt scaling):
    1. CatBoost_NativeText      (paired GBDT anchor with native text features)
    2. TabPFN_Local             (tabpfn 10.3.0 v3.5+ local GPU; stratified 3x8k bagging on >10k)
    3. TabICL_v2                (tabicl-classifier-v2-20260212.ckpt on GPU)
    4. TabM_GPU                 (pytabkit TabM_D_Classifier on GPU)
    5. RealMLP_GPU              (pytabkit RealMLP_TD_Classifier on GPU)
    6. EBM_GlassBox             (interpret ExplainableBoostingClassifier)

  Note on TabPFN-4: Released Dec 2026 by Prior Labs as API-exclusive (`tabpfn-client`);
  open weights are not locally hosted, so `tabpfn 10.3.0` runs the latest local weights.

  Track B / Hourly Queue Congestion Forecasting:
    - Native `amazon/chronos-2` (`Chronos2Pipeline.predict_df` with exogenous hour_of_day)
      compared against Multivariate VAR and seasonal lag fallback on n=217 test hours.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("SKRUB_DATA_DIRECTORY", str((_REPO_ROOT / ".cache" / "skrub_data").resolve()))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import gc
import importlib.util
import json
import logging
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, Pool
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
from sklearn.preprocessing import OrdinalEncoder

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from decision_adapters import _load_local_dotenv  # noqa: E402

_load_local_dotenv()

_spec_eval = importlib.util.spec_from_file_location("ed_eval_04", _THIS_DIR / "04_evaluate_tripod_ai.py")
assert _spec_eval is not None and _spec_eval.loader is not None
_eval04 = importlib.util.module_from_spec(_spec_eval)
sys.modules["ed_eval_04"] = _eval04
_spec_eval.loader.exec_module(_eval04)

_spec_02b = importlib.util.spec_from_file_location("ed_trad_02b", _THIS_DIR / "02b_traditional_and_tsfm_baselines.py")
assert _spec_02b is not None and _spec_02b.loader is not None
_mod02b = importlib.util.module_from_spec(_spec_02b)
sys.modules["ed_trad_02b"] = _mod02b
_spec_02b.loader.exec_module(_mod02b)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.wave1_parity")

COHORTS: list[dict[str, str]] = [
    {
        "name": "MIMIC_IV_ED_Demo_v2.2",
        "path": "data/processed/mimic_demo_v22/mimic_ed_benchmark_features.parquet",
        "target": "exceeds_4hr",
    },
    {
        "name": "Tier1A_Pooled_NHAMCS_63k",
        "path": "data/processed/nhamcs_2019_2022_pooled/nhamcs_pooled_benchmark_features.parquet",
        "target": "exceeds_4hr",
    },
    {
        "name": "CDC_NHAMCS_2022",
        "path": "data/processed/nhamcs_2022_ed/nhamcs_2022_benchmark_features.parquet",
        "target": "exceeds_4hr",
    },
    {
        "name": "Tier1B_Isfahan_143k",
        "path": "data/processed/isfahan_143k_ed/isfahan_143k_benchmark_features.parquet",
        "target": "admitted_from_ed",
    },
]

CANDIDATE_NUM_COLS = [
    "acuity", "age_years", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp",
    "pain_numeric", "has_missing_vitals", "critical_status", "need_fast_execute", "stupor_status",
    "arrival_hour", "arrival_dow", "arrival_month", "diurnal_volume", "diurnal_median_los",
    "shock_index", "modified_shock_index", "pulse_pressure",
]
CANDIDATE_CAT_COLS = ["gender", "arrival_transport"]


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _platt_calibrate(y_val: np.ndarray, p_val: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    eps = 1e-6
    pv = np.clip(np.asarray(p_val, dtype=float), eps, 1.0 - eps)
    pt = np.clip(np.asarray(p_test, dtype=float), eps, 1.0 - eps)
    if len(np.unique(y_val)) < 2:
        return pt
    lv = np.log(pv / (1.0 - pv)).reshape(-1, 1)
    lt = np.log(pt / (1.0 - pt)).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, max_iter=500)
    lr.fit(lv, y_val.astype(int))
    return lr.predict_proba(lt)[:, 1]


def _stratified_subsample_indices(y: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if len(y) <= max_rows:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx_pos = np.flatnonzero(y == 1)
    idx_neg = np.flatnonzero(y == 0)
    n_pos = max(1, int(round(max_rows * len(idx_pos) / len(y))))
    n_neg = max(1, max_rows - n_pos)
    pick_pos = rng.choice(idx_pos, size=min(n_pos, len(idx_pos)), replace=False)
    pick_neg = rng.choice(idx_neg, size=min(n_neg, len(idx_neg)), replace=False)
    out = np.concatenate([pick_pos, pick_neg])
    rng.shuffle(out)
    return out


def _batched_predict_proba(clf: Any, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    preds = []
    for start in range(0, len(X), batch_size):
        p = clf.predict_proba(X[start : start + batch_size])[:, 1]
        preds.append(p)
    return np.concatenate(preds, axis=0)


def _prepare_features(df: pd.DataFrame, target_col: str, seed: int = 42) -> dict[str, Any]:
    work = df.copy()
    sbp = pd.to_numeric(work["sbp"], errors="coerce") if "sbp" in work.columns else pd.Series(np.nan, index=work.index)
    dbp = pd.to_numeric(work["dbp"], errors="coerce") if "dbp" in work.columns else pd.Series(np.nan, index=work.index)
    hr = pd.to_numeric(work["heartrate"], errors="coerce") if "heartrate" in work.columns else pd.Series(np.nan, index=work.index)
    map_est = (sbp + 2.0 * dbp) / 3.0
    work["shock_index"] = np.where((hr > 0) & (sbp > 20), hr / sbp, np.nan)
    work["modified_shock_index"] = np.where((hr > 0) & (map_est > 20), hr / map_est, np.nan)
    work["pulse_pressure"] = np.where(sbp.notna() & dbp.notna(), sbp - dbp, np.nan)

    num_cols = [c for c in CANDIDATE_NUM_COLS if c in work.columns]
    cat_cols = [c for c in CANDIDATE_CAT_COLS if c in work.columns]

    tr = work[work["split"] == "train"].reset_index(drop=True)
    va = work[work["split"] == "val"].reset_index(drop=True)
    te = work[work["split"] == "test"].reset_index(drop=True)

    y_tr = tr[target_col].to_numpy(dtype=int)
    y_va = va[target_col].to_numpy(dtype=int)
    y_te = te[target_col].to_numpy(dtype=int)

    imp = SimpleImputer(strategy="median")
    X_num_tr = imp.fit_transform(tr[num_cols].astype(float))
    X_num_va = imp.transform(va[num_cols].astype(float))
    X_num_te = imp.transform(te[num_cols].astype(float))

    if cat_cols:
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_cat_tr = oe.fit_transform(tr[cat_cols].fillna("UNKNOWN").astype(str))
        X_cat_va = oe.transform(va[cat_cols].fillna("UNKNOWN").astype(str))
        X_cat_te = oe.transform(te[cat_cols].fillna("UNKNOWN").astype(str))
    else:
        X_cat_tr = np.empty((len(tr), 0))
        X_cat_va = np.empty((len(va), 0))
        X_cat_te = np.empty((len(te), 0))

    vec = TfidfVectorizer(max_features=400, ngram_range=(1, 2), min_df=2 if len(tr) > 300 else 1)
    tf_tr = vec.fit_transform(tr["chiefcomplaint"].fillna("none").astype(str))
    n_svd = min(24, max(2, tf_tr.shape[1] - 1), max(2, len(tr) - 1))
    svd = TruncatedSVD(n_components=n_svd, random_state=seed)
    X_txt_tr = svd.fit_transform(tf_tr)
    X_txt_va = svd.transform(vec.transform(va["chiefcomplaint"].fillna("none").astype(str)))
    X_txt_te = svd.transform(vec.transform(te["chiefcomplaint"].fillna("none").astype(str)))

    X_tr = np.hstack([X_num_tr, X_cat_tr, X_txt_tr]).astype(np.float32)
    X_va = np.hstack([X_num_va, X_cat_va, X_txt_va]).astype(np.float32)
    X_te = np.hstack([X_num_te, X_cat_te, X_txt_te]).astype(np.float32)

    return {
        "X_tr": X_tr, "y_tr": y_tr,
        "X_va": X_va, "y_va": y_va,
        "X_te": X_te, "y_te": y_te,
        "tr_df": tr, "va_df": va, "te_df": te,
        "num_cols": num_cols, "cat_cols": cat_cols,
    }


def _compute_row(cohort: str, model: str, mode: str, y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray, sec: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    pt_raw = np.clip(np.asarray(p_test, dtype=float), 1e-5, 1.0 - 1e-5)
    pt_cal = np.clip(_platt_calibrate(y_val, p_val, pt_raw), 1e-5, 1.0 - 1e-5)
    acc = float(accuracy_score(y_test, pt_cal >= 0.5))
    brier_cal = float(brier_score_loss(y_test, pt_cal))
    row = {
        "cohort": cohort,
        "model": model,
        "mode": mode,
        "n_test": int(len(y_test)),
        "auroc": round(float(roc_auc_score(y_test, pt_raw)), 4),
        "pr_auc": round(float(average_precision_score(y_test, pt_raw)), 4),
        "brier_raw": round(float(brier_score_loss(y_test, pt_raw)), 4),
        "brier_cal": round(brier_cal, 4),
        "ece_15bin_cal": round(float(_eval04.compute_ece(y_test, pt_cal, n_bins=15)), 4),
        "aa_decision_score": round(float(50.0 * (1.0 + acc - brier_cal)), 2),
        "prob_std": round(float(np.std(pt_raw)), 4),
        "fit_predict_sec": round(float(sec), 2),
    }
    if extra:
        row.update(extra)
    return row


def evaluate_cohort(cohort_cfg: dict[str, str], seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cname = cohort_cfg["name"]
    logger.info("=== Wave 1 Parity Evaluation: %s (target=%s) ===", cname, cohort_cfg["target"])
    df = pd.read_parquet(cohort_cfg["path"])
    prep = _prepare_features(df, cohort_cfg["target"], seed=seed)
    X_tr, y_tr = prep["X_tr"], prep["y_tr"]
    X_va, y_va = prep["X_va"], prep["y_va"]
    X_te, y_te = prep["X_te"], prep["y_te"]

    rows: list[dict[str, Any]] = []
    probs_test_map: dict[str, np.ndarray] = {}

    # 1. CatBoost_NativeText (paired anchor)
    t0 = time.perf_counter()
    cb_cols = prep["num_cols"] + prep["cat_cols"] + ["chiefcomplaint"]
    tr_cb, va_cb, te_cb = prep["tr_df"][cb_cols].copy(), prep["va_df"][cb_cols].copy(), prep["te_df"][cb_cols].copy()
    for frame in (tr_cb, va_cb, te_cb):
        for c in prep["cat_cols"]:
            frame[c] = frame[c].fillna("UNKNOWN").astype(str)
        frame["chiefcomplaint"] = frame["chiefcomplaint"].fillna("none").astype(str).replace("", "none")
    cb = CatBoostClassifier(iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=False, early_stopping_rounds=50)
    cb.fit(Pool(tr_cb, y_tr, cat_features=prep["cat_cols"], text_features=["chiefcomplaint"]), eval_set=Pool(va_cb, y_va, cat_features=prep["cat_cols"], text_features=["chiefcomplaint"]))
    p_va_cb = cb.predict_proba(Pool(va_cb, cat_features=prep["cat_cols"], text_features=["chiefcomplaint"]))[:, 1]
    p_te_cb = cb.predict_proba(Pool(te_cb, cat_features=prep["cat_cols"], text_features=["chiefcomplaint"]))[:, 1]
    sec = time.perf_counter() - t0
    probs_test_map["CatBoost_NativeText"] = p_te_cb
    rows.append(_compute_row(cname, "CatBoost_NativeText", "native", y_va, p_va_cb, y_te, p_te_cb, sec))
    logger.info("[%s | CatBoost_NativeText] AUROC=%.4f (%.1fs)", cname, rows[-1]["auroc"], sec)

    # 2. TabPFN_Local (tabpfn 10.3.0)
    try:
        from tabpfn import TabPFNClassifier  # type: ignore[import-untyped]
        from tabpfn.constants import ModelVersion  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        use_bagging = len(X_tr) > 10_000
        n_bags = 3 if use_bagging else 1
        bag_ctx_size = 4_000 if use_bagging else len(X_tr)
        pv_bags, pt_bags = [], []
        used_ver = "default_latest"
        for bag_i in range(n_bags):
            idx_sub = _stratified_subsample_indices(y_tr, bag_ctx_size, seed=seed + bag_i * 101)
            Xb, yb = X_tr[idx_sub], y_tr[idx_sub]
            clf = None
            for label, ctor in [
                ("tabpfn_v3.5_default", lambda: TabPFNClassifier(n_estimators=4, device="cuda", kv_cache_precision="int8", memory_saving_mode=True, ignore_pretraining_limits=True, random_state=seed + bag_i)),
                ("tabpfn_v2.5", lambda: TabPFNClassifier.create_default_for_version(ModelVersion.V2_5, n_estimators=4, device="cuda", ignore_pretraining_limits=True, random_state=seed + bag_i)),
                ("tabpfn_v2", lambda: TabPFNClassifier.create_default_for_version(ModelVersion.V2, n_estimators=4, device="cuda", ignore_pretraining_limits=True, random_state=seed + bag_i)),
            ]:
                try:
                    c_try = ctor()
                    c_try.fit(Xb, yb)
                    clf = c_try
                    used_ver = label
                    break
                except Exception as inner_exc:
                    logger.warning("[%s | TabPFN %s] init/fit fallback: %s", cname, label, inner_exc)
                    _free_gpu()
            if clf is None:
                raise RuntimeError("All TabPFN versions failed to fit")
            pv_bags.append(_batched_predict_proba(clf, X_va, batch_size=512))
            pt_bags.append(_batched_predict_proba(clf, X_te, batch_size=512))
            del clf
            _free_gpu()
        p_va_pfn = np.mean(pv_bags, axis=0)
        p_te_pfn = np.mean(pt_bags, axis=0)
        sec = time.perf_counter() - t0
        probs_test_map["TabPFN_Local"] = p_te_pfn
        rows.append(_compute_row(cname, "TabPFN_Local", "native_gpu", y_va, p_va_pfn, y_te, p_te_pfn, sec, {"checkpoint_info": f"{used_ver}; bags={n_bags}x{len(idx_sub)}"}))
        logger.info("[%s | TabPFN_Local (%s)] AUROC=%.4f (%.1fs)", cname, used_ver, rows[-1]["auroc"], sec)
    except Exception as exc:
        logger.warning("[%s | TabPFN_Local] failed gracefully: %s", cname, exc)
        rows.append({"cohort": cname, "model": "TabPFN_Local", "mode": "error", "error": str(exc)})
    finally:
        _free_gpu()

    # 2b. TabPFN4_API (Prior Labs tabpfn-client v4_default on public de-identified cohorts)
    tabpfn_token = os.environ.get("TABPFN_TOKEN", "").strip()
    if tabpfn_token:
        try:
            import tabpfn_client  # type: ignore[import-untyped]

            tabpfn_client.set_access_token(tabpfn_token)
            t0 = time.perf_counter()
            max_api_rows = 50_000
            idx_v4 = _stratified_subsample_indices(y_tr, max_api_rows, seed=seed)
            Xv4, yv4 = X_tr[idx_v4], y_tr[idx_v4]
            try:
                clf_v4 = tabpfn_client.TabPFNClassifier(
                    model_path="v4_default",
                    n_estimators=4,
                    ignore_pretraining_limits=True,
                    random_state=seed,
                )
                clf_v4.fit(Xv4, yv4)
            except Exception as fit_exc:
                if len(Xv4) <= 10_000:
                    raise
                logger.warning("[%s | TabPFN4_API] full-ctx fit retry at 10k rows (%s)", cname, fit_exc)
                idx_v4 = _stratified_subsample_indices(y_tr, 10_000, seed=seed)
                Xv4, yv4 = X_tr[idx_v4], y_tr[idx_v4]
                clf_v4 = tabpfn_client.TabPFNClassifier(
                    model_path="v4_default",
                    n_estimators=4,
                    ignore_pretraining_limits=True,
                    random_state=seed,
                )
                clf_v4.fit(Xv4, yv4)
            p_va_v4 = _batched_predict_proba(clf_v4, X_va, batch_size=4096)
            p_te_v4 = _batched_predict_proba(clf_v4, X_te, batch_size=4096)
            sec = time.perf_counter() - t0
            probs_test_map["TabPFN4_API"] = p_te_v4
            rows.append(_compute_row(cname, "TabPFN4_API", "live_api", y_va, p_va_v4, y_te, p_te_v4, sec, {"checkpoint_info": f"v4_default; ctx={len(idx_v4)}"}))
            logger.info("[%s | TabPFN4_API (v4_default, ctx=%d)] AUROC=%.4f (%.1fs)", cname, len(idx_v4), rows[-1]["auroc"], sec)
        except Exception as exc:
            logger.warning("[%s | TabPFN4_API] failed gracefully: %s", cname, exc)
            rows.append({"cohort": cname, "model": "TabPFN4_API", "mode": "error", "error": str(exc)})
    else:
        rows.append({"cohort": cname, "model": "TabPFN4_API", "mode": "skipped", "error": "TABPFN_TOKEN not set"})

    # 3. TabICL_v2
    try:
        from tabicl import TabICLClassifier  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        idx_icl = _stratified_subsample_indices(y_tr, 10_000, seed=seed)
        icl = TabICLClassifier(n_estimators=4, device="cuda", use_amp="auto", batch_size=2, random_state=seed)
        icl.fit(X_tr[idx_icl], y_tr[idx_icl])
        p_va_icl = _batched_predict_proba(icl, X_va, batch_size=2048)
        p_te_icl = _batched_predict_proba(icl, X_te, batch_size=2048)
        sec = time.perf_counter() - t0
        probs_test_map["TabICL_v2"] = p_te_icl
        rows.append(_compute_row(cname, "TabICL_v2", "native_gpu", y_va, p_va_icl, y_te, p_te_icl, sec, {"checkpoint_info": f"{icl.checkpoint_version}; ctx={len(idx_icl)}"}))
        logger.info("[%s | TabICL_v2] AUROC=%.4f (%.1fs)", cname, rows[-1]["auroc"], sec)
        del icl
    except Exception as exc:
        logger.warning("[%s | TabICL_v2] failed gracefully: %s", cname, exc)
        rows.append({"cohort": cname, "model": "TabICL_v2", "mode": "error", "error": str(exc)})
    finally:
        _free_gpu()

    # 4. TabM_GPU
    try:
        from pytabkit import TabM_D_Classifier  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        tabm = TabM_D_Classifier(device="cuda", n_epochs=40, patience=8, random_state=seed, verbosity=0)
        tabm.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        p_va_tm = _batched_predict_proba(tabm, X_va, batch_size=4096)
        p_te_tm = _batched_predict_proba(tabm, X_te, batch_size=4096)
        sec = time.perf_counter() - t0
        probs_test_map["TabM_GPU"] = p_te_tm
        rows.append(_compute_row(cname, "TabM_GPU", "native_gpu", y_va, p_va_tm, y_te, p_te_tm, sec))
        logger.info("[%s | TabM_GPU] AUROC=%.4f (%.1fs)", cname, rows[-1]["auroc"], sec)
        del tabm
    except Exception as exc:
        logger.warning("[%s | TabM_GPU] failed gracefully: %s", cname, exc)
        rows.append({"cohort": cname, "model": "TabM_GPU", "mode": "error", "error": str(exc)})
    finally:
        _free_gpu()

    # 5. RealMLP_GPU
    try:
        from pytabkit import RealMLP_TD_Classifier  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        rmlp = RealMLP_TD_Classifier(device="cuda", n_epochs=40, random_state=seed, verbosity=0)
        rmlp.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        p_va_rm = _batched_predict_proba(rmlp, X_va, batch_size=4096)
        p_te_rm = _batched_predict_proba(rmlp, X_te, batch_size=4096)
        sec = time.perf_counter() - t0
        probs_test_map["RealMLP_GPU"] = p_te_rm
        rows.append(_compute_row(cname, "RealMLP_GPU", "native_gpu", y_va, p_va_rm, y_te, p_te_rm, sec))
        logger.info("[%s | RealMLP_GPU] AUROC=%.4f (%.1fs)", cname, rows[-1]["auroc"], sec)
        del rmlp
    except Exception as exc:
        logger.warning("[%s | RealMLP_GPU] failed gracefully: %s", cname, exc)
        rows.append({"cohort": cname, "model": "RealMLP_GPU", "mode": "error", "error": str(exc)})
    finally:
        _free_gpu()

    # 6. EBM_GlassBox
    try:
        from interpret.glassbox import ExplainableBoostingClassifier  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        ebm = ExplainableBoostingClassifier(random_state=seed, max_bins=128, interactions=10, n_jobs=-1)
        ebm.fit(X_tr, y_tr)
        p_va_ebm = ebm.predict_proba(X_va)[:, 1]
        p_te_ebm = ebm.predict_proba(X_te)[:, 1]
        sec = time.perf_counter() - t0
        probs_test_map["EBM_GlassBox"] = p_te_ebm
        rows.append(_compute_row(cname, "EBM_GlassBox", "native", y_va, p_va_ebm, y_te, p_te_ebm, sec))
        logger.info("[%s | EBM_GlassBox] AUROC=%.4f (%.1fs)", cname, rows[-1]["auroc"], sec)
    except Exception as exc:
        logger.warning("[%s | EBM_GlassBox] failed gracefully: %s", cname, exc)
        rows.append({"cohort": cname, "model": "EBM_GlassBox", "mode": "error", "error": str(exc)})

    # Paired DeLong vs CatBoost_NativeText
    delong_vs_cb: dict[str, Any] = {}
    p_anchor = np.clip(probs_test_map["CatBoost_NativeText"], 1e-5, 1.0 - 1e-5)
    for mname, pm in probs_test_map.items():
        if mname == "CatBoost_NativeText":
            continue
        delong_vs_cb[mname] = _eval04.delong_roc_test_non_nested(y_te, p_anchor, np.clip(pm, 1e-5, 1.0 - 1e-5))

    return rows, delong_vs_cb


def evaluate_native_chronos2(seed: int = 42) -> dict[str, Any]:
    """Run genuine cached `amazon/chronos-2` Chronos2Pipeline with exogenous `hour_of_day` on Track B hourly wait."""
    try:
        from chronos import Chronos2Pipeline  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        _, h_df = _mod02b.simulate_track_b_queue_events(n_hours=720, n_beds=45, seed=seed)
        h_df = h_df.sort_values("hour_idx").reset_index(drop=True).copy()
        cut = int(len(h_df) * 0.70)
        tr_h, te_h = h_df.iloc[:cut].copy(), h_df.iloc[cut:].copy()

        ts_all = pd.date_range("2025-01-01", periods=len(h_df), freq="h")
        ctx_df = pd.DataFrame({
            "item_id": "ED_MAIN",
            "timestamp": ts_all[:cut],
            "target": tr_h["mean_wait_min"].to_numpy(dtype=float),
            "hour_of_day": tr_h["hour_of_day"].to_numpy(dtype=float),
        })
        fut_df = pd.DataFrame({
            "item_id": "ED_MAIN",
            "timestamp": ts_all[cut:],
            "hour_of_day": te_h["hour_of_day"].to_numpy(dtype=float),
        })
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu", local_files_only=True)
        pred_df = pipe.predict_df(ctx_df, future_df=fut_df, prediction_length=len(te_h), quantile_levels=[0.1, 0.5, 0.9])
        p10 = np.clip(pred_df["0.1"].to_numpy(dtype=float), 0.0, None)
        p50 = np.clip(pred_df["0.5"].to_numpy(dtype=float), 0.0, None)
        p90 = np.maximum(p50, pred_df["0.9"].to_numpy(dtype=float))
        y_true = te_h["mean_wait_min"].to_numpy(dtype=float)

        cov = float(np.mean((y_true >= p10) & (y_true <= p90)))
        width = float(np.mean(p90 - p10))
        res = {
            "status": "ok",
            "mode": "native_chronos2",
            "n_train_hours": len(tr_h),
            "n_test_hours": len(te_h),
            "mae_wait_min": round(float(mean_absolute_error(y_true, p50)), 2),
            "rmse_wait_min": round(float(root_mean_squared_error(y_true, p50)), 2),
            "p10_p90_empirical_coverage": round(cov, 4),
            "p10_p90_mean_width_min": round(width, 2),
            "runtime_sec": round(time.perf_counter() - t0, 2),
        }
        del pipe
        _free_gpu()
        logger.info("[Track B | Native Chronos-2] MAE=%.2fm RMSE=%.2fm Cov=%.2f%% Width=%.1fm", res["mae_wait_min"], res["rmse_wait_min"], 100.0 * cov, width)
        return res
    except Exception as exc:
        logger.warning("[Track B | Native Chronos-2] failed gracefully: %s", exc)
        return {"status": "error", "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1 Tabular & Chronos-2 Parity Benchmark")
    parser.add_argument("--output-dir", type=str, default="artifacts/wave1_parity_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-cohort", type=str, default="", help="Optional single cohort name to evaluate and merge into existing summary.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)

    all_rows: list[dict[str, Any]] = []
    delong_by_cohort: dict[str, Any] = {}
    chronos_res: dict[str, Any] = {"status": "pending"}

    summary_path = out_dir / "wave1_parity_summary.json"
    if args.only_cohort and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        all_rows = [r for r in existing.get("leaderboard", []) if r.get("cohort") != args.only_cohort]
        delong_by_cohort = dict(existing.get("delong_vs_catboost", {}))
        delong_by_cohort.pop(args.only_cohort, None)
        chronos_res = existing.get("track_b_native_chronos2", {"status": "pending"})

    def _flush() -> None:
        df_out = pd.DataFrame(all_rows)
        df_out.to_csv(out_dir / "wave1_parity_leaderboard.csv", index=False)
        summary = {
            "status": "ok",
            "seed": args.seed,
            "tabpfn4_note": (
                "TabPFN-4 (v4_default) is API-exclusive via tabpfn-client and evaluated live on public "
                "de-identified benchmark cohorts only; local tabpfn 10.3.0 (v3.5) and TabICL v2 run "
                "on-premise on RTX 4060 GPU for strict clinical PHI governance."
            ),
            "leaderboard": df_out.replace({np.nan: None}).to_dict(orient="records"),
            "delong_vs_catboost": delong_by_cohort,
            "track_b_native_chronos2": chronos_res,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    selected_cohorts = [c for c in COHORTS if not args.only_cohort or c["name"] == args.only_cohort]
    for cfg in selected_cohorts:
        if not Path(cfg["path"]).exists():
            logger.warning("Missing cohort parquet %s; skipping.", cfg["path"])
            continue
        c_rows, c_delong = evaluate_cohort(cfg, seed=args.seed)
        all_rows.extend(c_rows)
        delong_by_cohort[cfg["name"]] = c_delong
        _flush()

    if not args.only_cohort or chronos_res.get("status") != "ok":
        chronos_res = evaluate_native_chronos2(seed=args.seed)
    _flush()
    logger.info("Saved Wave 1 parity evaluation to %s", out_dir)


if __name__ == "__main__":
    main()
