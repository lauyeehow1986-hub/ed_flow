"""
run_live_system1_eval.py
------------------------
Runs LIVE open-weight System-1 decision models (`verdict-1.4-151m`,
`liquid-d1-omni-600m`, `openjev-qwen3.5-2b`, plus optional `liquid-d1-2b`,
`openjev-qwen3-4b`, and hosted `jev-1.14.0` when `TYPESAFE_API_KEY` is set)
sequentially on RTX 4060 GPU / CPU across:

  1. Tier 1A: Stratified n = 200 test visits from Pooled CDC NHAMCS 2019-2022 (63,019 stays),
     target `y_exceeds_4hr` via `exceeds_4hr_stay.normalized_p_exceeds_4hr`, compared against
     trained `CatBoost_NativeText`, `LightGBM_Gamma`, `XGBoost_AFT`, `Log_Gamma_GLM`, and
     `NEWS2_RCP2017_Bedside` with Sun & Xu DeLong AUROC p-values.
  2. Tier 1B: Stratified n = 200 test visits from Isfahan Teaching Hospital ED (143,516 stays),
     target `admitted_from_ed` via `disposition_pathway.probabilities["ADMITTED"]`, compared
     against leak-free trained `CatBoost_NativeText` and `LightGBM_Triage` on identical stays.
  3. Live AA-Symmetry & Batch Interference Audit (n = 20 Tier 1A visits):
     NOUL negation, choice option reversal, JSON key shuffle, repeat determinism, and
     cross-question batch drift.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from decision_adapters import (  # noqa: E402
    DECISION_MODEL_REGISTRY,
    DecisionModelAdapter,
    SQLiteDecisionCache,
    _load_local_dotenv,
    run_symmetry_and_batch_interference_audit,
)

_spec_eval = importlib.util.spec_from_file_location("ed_eval_04", _THIS_DIR / "04_evaluate_tripod_ai.py")
assert _spec_eval is not None and _spec_eval.loader is not None
_eval_mod = importlib.util.module_from_spec(_spec_eval)
sys.modules["ed_eval_04"] = _eval_mod
_spec_eval.loader.exec_module(_eval_mod)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.live_sys1")

DEFAULT_MODELS = [
    "verdict-1.4-151m",
    "liquid-d1-omni-600m",
    "openjev-qwen3.5-2b",
    "ollama-medgemma2-e4b",
    "liquid-d1-2b",
    "jev-1.14.0",
]

TIER1A_BASELINES = [
    "CatBoost_NativeText",
    "LightGBM_Gamma",
    "XGBoost_AFT",
    "Log_Gamma_GLM",
    "NEWS2_RCP2017_Bedside",
]


def _stratified_sample(df: pd.DataFrame, target_col: str, n_target: int, seed: int = 42) -> pd.DataFrame:
    if n_target >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    tmp = df.copy()
    ac_series = tmp["acuity"].fillna(3).astype(int).astype(str) if "acuity" in tmp.columns else "3"
    tmp["_stratum"] = tmp[target_col].astype(int).astype(str) + "_" + ac_series
    picked: list[int] = []
    for _, grp in tmp.groupby("_stratum", sort=True):
        k = max(1, int(round(len(grp) / len(tmp) * n_target)))
        k = min(k, len(grp))
        picked.extend(rng.choice(grp.index.to_numpy(), size=k, replace=False).tolist())
    if len(picked) > n_target:
        picked = rng.choice(np.array(picked), size=n_target, replace=False).tolist()
    elif len(picked) < n_target:
        rem = [idx for idx in tmp.index.tolist() if idx not in set(picked)]
        picked.extend(rng.choice(np.array(rem), size=min(len(rem), n_target - len(picked)), replace=False).tolist())
    return df.loc[sorted(picked)].reset_index(drop=True)


def _row_to_nhamcs_state(r: Any) -> dict[str, Any]:
    return {
        "stay_id": int(r.stay_id),
        "chiefcomplaint": str(getattr(r, "chiefcomplaint", "") or ""),
        "arrival_transport": str(getattr(r, "arrival_transport", "UNKNOWN") or "UNKNOWN"),
        "acuity": int(r.acuity) if pd.notna(r.acuity) else None,
        "temperature_f": round(float(r.temperature_f), 1) if pd.notna(r.temperature_f) else None,
        "heartrate": round(float(r.heartrate), 1) if pd.notna(r.heartrate) else None,
        "resprate": round(float(r.resprate), 1) if pd.notna(r.resprate) else None,
        "o2sat": round(float(r.o2sat), 1) if pd.notna(r.o2sat) else None,
        "sbp": round(float(r.sbp), 1) if pd.notna(r.sbp) else None,
        "dbp": round(float(r.dbp), 1) if pd.notna(r.dbp) else None,
        "pain_numeric": round(float(r.pain_numeric), 1) if pd.notna(r.pain_numeric) else None,
        "arrival_hour": int(r.arrival_hour),
        "arrival_dow": int(r.arrival_dow),
        "queue_length_t0": int(round(float(getattr(r, "queue_length_t0", 0.0) or 0.0))),
        "diurnal_volume": round(float(getattr(r, "diurnal_volume", 0.0) or 0.0), 1),
    }


def _row_to_isfahan_state(r: Any) -> dict[str, Any]:
    return {
        "stay_id": int(r.stay_id),
        "age_years": int(round(float(r.age_years))) if pd.notna(getattr(r, "age_years", np.nan)) else None,
        "gender": str(getattr(r, "gender", "UNKNOWN") or "UNKNOWN"),
        "chiefcomplaint": str(getattr(r, "chiefcomplaint", "") or ""),
        "arrival_transport": str(getattr(r, "arrival_transport", "UNKNOWN") or "UNKNOWN"),
        "acuity": int(r.acuity) if pd.notna(r.acuity) else None,
        "critical_status": int(getattr(r, "critical_status", 0) or 0),
        "need_fast_execute": int(getattr(r, "need_fast_execute", 0) or 0),
        "stupor_status": int(getattr(r, "stupor_status", 0) or 0),
        "temperature_f": round(float(r.temperature_f), 1) if pd.notna(r.temperature_f) else None,
        "heartrate": round(float(r.heartrate), 1) if pd.notna(r.heartrate) else None,
        "resprate": round(float(r.resprate), 1) if pd.notna(r.resprate) else None,
        "o2sat": round(float(r.o2sat), 1) if pd.notna(r.o2sat) else None,
        "sbp": round(float(r.sbp), 1) if pd.notna(r.sbp) else None,
        "dbp": round(float(r.dbp), 1) if pd.notna(r.dbp) else None,
        "pain_numeric": round(float(r.pain_numeric), 1) if pd.notna(r.pain_numeric) else None,
        "arrival_hour": int(r.arrival_hour),
        "diurnal_volume": round(float(getattr(r, "diurnal_volume", 0.0) or 0.0), 1),
    }


def _score_states(adapter: DecisionModelAdapter, states: list[dict[str, Any]], tag: str) -> tuple[list[dict[str, Any]], list[float]]:
    outputs: list[dict[str, Any]] = []
    latencies: list[float] = []
    n = len(states)
    for idx, st in enumerate(states):
        res = adapter.score_visit(st)
        outputs.append(res["response"])
        latencies.append(float(res["latency_ms"]))
        if (idx + 1) % 50 == 0 or (idx + 1) == n:
            logger.info("[%s | %s] %d/%d scored (mean %.1f ms/visit)", tag, adapter.spec.model_id, idx + 1, n, float(np.mean(latencies)))
    return outputs, latencies


def _add_isfahan_engineered(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    sbp = pd.to_numeric(work["sbp"], errors="coerce")
    dbp = pd.to_numeric(work["dbp"], errors="coerce")
    hr = pd.to_numeric(work["heartrate"], errors="coerce")
    map_est = (sbp + 2.0 * dbp) / 3.0
    work["shock_index"] = np.where((hr > 0) & (sbp > 20), hr / sbp, np.nan)
    work["modified_shock_index"] = np.where((hr > 0) & (map_est > 20), hr / map_est, np.nan)
    work["pulse_pressure"] = np.where(sbp.notna() & dbp.notna(), sbp - dbp, np.nan)
    return work


def _train_isfahan_baselines(df_isf: pd.DataFrame, te_sub_df: pd.DataFrame, seed: int = 42) -> dict[str, np.ndarray]:
    work = _add_isfahan_engineered(df_isf)
    te_all = _add_isfahan_engineered(te_sub_df).reset_index(drop=True)

    num_cols = [
        "acuity", "age_years", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp",
        "pain_numeric", "has_missing_vitals", "critical_status", "need_fast_execute", "stupor_status",
        "arrival_hour", "arrival_dow", "arrival_month", "diurnal_volume",
        "shock_index", "modified_shock_index", "pulse_pressure",
    ]
    cat_cols = ["gender", "arrival_transport"]
    text_col = "chiefcomplaint"

    tr = work[work["split"] == "train"].reset_index(drop=True)
    va = work[work["split"] == "val"].reset_index(drop=True)

    y_tr = tr["admitted_from_ed"].to_numpy(dtype=int)
    y_va = va["admitted_from_ed"].to_numpy(dtype=int)

    def _platt(pv: np.ndarray, pt: np.ndarray) -> np.ndarray:
        eps = 1e-6
        lv = np.log(np.clip(pv, eps, 1 - eps) / (1 - np.clip(pv, eps, 1 - eps))).reshape(-1, 1)
        lt = np.log(np.clip(pt, eps, 1 - eps) / (1 - np.clip(pt, eps, 1 - eps))).reshape(-1, 1)
        cal = LogisticRegression(C=1e4, max_iter=500).fit(lv, y_va)
        return cal.predict_proba(lt)[:, 1]

    # LightGBM
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("txt", TfidfVectorizer(max_features=300, ngram_range=(1, 2)), text_col),
    ])
    X_tr = prep.fit_transform(tr[num_cols + cat_cols + [text_col]].assign(**{text_col: tr[text_col].fillna("")}))
    X_va = prep.transform(va[num_cols + cat_cols + [text_col]].assign(**{text_col: va[text_col].fillna("")}))
    X_te = prep.transform(te_all[num_cols + cat_cols + [text_col]].assign(**{text_col: te_all[text_col].fillna("")}))
    lgb_clf = lgb.LGBMClassifier(n_estimators=450, learning_rate=0.05, num_leaves=63, subsample_for_bin=50000, random_state=seed, n_jobs=-1, verbose=-1)
    lgb_clf.fit(X_tr, y_tr)
    p_lgb = _platt(lgb_clf.predict_proba(X_va)[:, 1], lgb_clf.predict_proba(X_te)[:, 1])

    # CatBoost NativeText
    cb_cols = num_cols + cat_cols + [text_col]
    tr_cb, va_cb, te_cb = tr[cb_cols].copy(), va[cb_cols].copy(), te_all[cb_cols].copy()
    for frame in (tr_cb, va_cb, te_cb):
        for c in cat_cols:
            frame[c] = frame[c].fillna("UNKNOWN").astype(str)
        frame[text_col] = frame[text_col].fillna("none").astype(str).replace("", "none")
    cb = CatBoostClassifier(iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=False, early_stopping_rounds=50)
    cb.fit(Pool(tr_cb, y_tr, cat_features=cat_cols, text_features=[text_col]), eval_set=Pool(va_cb, y_va, cat_features=cat_cols, text_features=[text_col]))
    p_cb = _platt(cb.predict_proba(Pool(va_cb, cat_features=cat_cols, text_features=[text_col]))[:, 1], cb.predict_proba(Pool(te_cb, cat_features=cat_cols, text_features=[text_col]))[:, 1])

    return {"CatBoost_NativeText": p_cb, "LightGBM_Triage": p_lgb}


def _bin_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=float), 1e-5, 1.0 - 1e-5)
    acc = float(accuracy_score(y_true, p >= 0.5))
    brier = float(brier_score_loss(y_true, p))
    return {
        "auroc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(brier, 4),
        "ece_15bin": round(float(_eval_mod.compute_ece(y_true, p, n_bins=15)), 4),
        "aa_decision_score": round(float(50.0 * (1.0 + acc - brier)), 2),
        "prob_std": round(float(np.std(p)), 4),
        "prob_unique": int(len(np.unique(np.round(p, 4)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Open-Weight & API System-1 ED Benchmark (Tier 1A + Tier 1B)")
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    parser.add_argument("--n-visits", type=int, default=200)
    parser.add_argument("--n-symmetry", type=int, default=20)
    parser.add_argument("--ollama-max-visits", type=int, default=100)
    parser.add_argument("--ollama-max-symmetry", type=int, default=12)
    parser.add_argument("--output-dir", type=str, default="artifacts/live_system1_eval")
    parser.add_argument("--nhamcs-run-dir", type=str, default="artifacts/nhamcs_2019_2022_pooled_run")
    parser.add_argument("--nhamcs-features", type=str, default="data/processed/nhamcs_2019_2022_pooled/nhamcs_pooled_benchmark_features.parquet")
    parser.add_argument("--isfahan-features", type=str, default="data/processed/isfahan_143k_ed/isfahan_143k_benchmark_features.parquet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _load_local_dotenv()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = SQLiteDecisionCache(out_dir / "live_system1_cache.sqlite")

    try:
        # ---- Load Cohort 1: Tier 1A Pooled NHAMCS (n = args.n_visits) ----
        nh_pred = pd.read_parquet(Path(args.nhamcs_run_dir) / "merged_predictions" / "test_predictions.parquet")
        nh_feat = pd.read_parquet(args.nhamcs_features)
        nh_joined = nh_pred[["stay_id", "y_exceeds_4hr"]].merge(nh_feat[["stay_id", "acuity"]], on="stay_id", how="left")
        nh_sampled_ids = _stratified_sample(nh_joined, "y_exceeds_4hr", args.n_visits, seed=args.seed)["stay_id"].to_numpy()
        nh_pred_sub = nh_pred.set_index("stay_id").loc[nh_sampled_ids].reset_index()
        nh_feat_sub = nh_feat.set_index("stay_id").loc[nh_sampled_ids].reset_index()
        if "congestion_decile" in nh_pred_sub.columns:
            nh_feat_sub["queue_length_t0"] = (nh_pred_sub["congestion_decile"].to_numpy(dtype=float) - 1.0) * 1.5
        else:
            nh_feat_sub["queue_length_t0"] = 0.0
        nh_states = [_row_to_nhamcs_state(r) for r in nh_feat_sub.itertuples()]

        # ---- Load Cohort 2: Tier 1B Isfahan 143k (n = args.n_visits) ----
        isf_df = pd.read_parquet(args.isfahan_features)
        isf_test_all = isf_df[isf_df["split"] == "test"].reset_index(drop=True)
        isf_sub = _stratified_sample(isf_test_all, "admitted_from_ed", args.n_visits, seed=args.seed)
        isf_states = [_row_to_isfahan_state(r) for r in isf_sub.itertuples()]
        logger.info("Training Tier 1B Isfahan leak-free CatBoost & LightGBM baselines on n=%d train+val stays...", int((isf_df["split"] != "test").sum()))
        isf_baseline_probs = _train_isfahan_baselines(isf_df, isf_sub, seed=args.seed)

        yt_1a_4h = nh_pred_sub["y_exceeds_4hr"].to_numpy(dtype=int)
        yt_1a_med = nh_pred_sub["y_requires_med"].to_numpy(dtype=int)
        yt_1a_los = nh_pred_sub["y_los_min"].to_numpy(dtype=float)
        yt_1a_disp = nh_pred_sub["y_competing_dispo"].astype(str).to_numpy()
        yt_1b_adm = isf_sub["admitted_from_ed"].to_numpy(dtype=int)

        requested_models = [m.strip() for m in args.models.split(",") if m.strip()]
        model_statuses: dict[str, Any] = {}
        tier1a_rows: list[dict[str, Any]] = []
        tier1b_rows: list[dict[str, Any]] = []
        delong_1a: dict[str, Any] = {}
        delong_1b: dict[str, Any] = {}
        symmetry_audits: dict[str, Any] = {}

        for mid in requested_models:
            if mid not in DECISION_MODEL_REGISTRY:
                model_statuses[mid] = {"status": "unknown_model"}
                continue
            spec = DECISION_MODEL_REGISTRY[mid]
            if mid == "jev-1.14.0" and not os.environ.get(spec.api_key_env):
                model_statuses[mid] = {
                    "status": "pending_api_key",
                    "reason": f"Add {spec.api_key_env}=<your_key> to .env and re-run.",
                }
                logger.info("[%s] status=pending_api_key (%s not set in .env)", mid, spec.api_key_env)
                continue

            base_url = spec.default_base_url if (mid == "jev-1.14.0" or spec.protocol == "ollama_local") else f"hf://{mid}"
            mode_label = "live_api" if mid == "jev-1.14.0" else ("live_ollama" if spec.protocol == "ollama_local" else "live_gpu_hf")
            timeout_s = 120.0 if spec.protocol == "ollama_local" else 60.0
            n_m_1a = min(len(nh_states), args.ollama_max_visits) if spec.protocol == "ollama_local" else len(nh_states)
            n_m_1b = min(len(isf_states), args.ollama_max_visits) if spec.protocol == "ollama_local" else len(isf_states)
            n_m_sym = min(len(nh_states), args.ollama_max_symmetry) if spec.protocol == "ollama_local" else min(len(nh_states), args.n_symmetry)
            adapter: DecisionModelAdapter | None = None
            try:
                adapter = DecisionModelAdapter(mid, mode="live", cache=cache, base_url=base_url, timeout_sec=timeout_s)
                outs_1a, lats_1a = _score_states(adapter, nh_states[:n_m_1a], "Tier1A-NHAMCS")
                outs_1b, lats_1b = _score_states(adapter, isf_states[:n_m_1b], "Tier1B-Isfahan")
                sym_audit = run_symmetry_and_batch_interference_audit(adapter, nh_states[:n_m_sym], n_repeats=3)
                symmetry_audits[spec.display_name] = sym_audit

                # Tier 1A metrics
                p4_1a = np.array([float(r["answers"]["exceeds_4hr_stay"]["normalized_p_exceeds_4hr"]) for r in outs_1a], dtype=float)
                pmed_1a = np.array([float(r["answers"]["requires_ed_medication"]["value"]) for r in outs_1a], dtype=float)
                pdisp_1a = np.array([str(r["answers"]["disposition_pathway"]["choice"]) for r in outs_1a])
                plos_1a = np.array([
                    float(r["answers"]["los_minutes_estimate"]["number"] if "los_minutes_estimate" in r["answers"] else r["answers"]["los_severity_band"]["implied_los_min"])
                    for r in outs_1a
                ], dtype=float)
                m1a = _bin_metrics(yt_1a_4h[:n_m_1a], p4_1a)
                all_pass_1a = float(np.mean(((p4_1a >= 0.5).astype(int) == yt_1a_4h[:n_m_1a]) & ((pmed_1a >= 0.5).astype(int) == yt_1a_med[:n_m_1a]) & (pdisp_1a == yt_1a_disp[:n_m_1a])))
                tier1a_rows.append({
                    "cohort": "Tier1A_Pooled_NHAMCS_63k",
                    "n_visits": n_m_1a,
                    "model": spec.display_name,
                    "mode": mode_label,
                    **m1a,
                    "all_pass_visit_acc": round(all_pass_1a, 4),
                    "mae_los_min": round(float(mean_absolute_error(yt_1a_los[:n_m_1a], plos_1a)), 2),
                    "rmse_los_min": round(float(root_mean_squared_error(yt_1a_los[:n_m_1a], plos_1a)), 2),
                    "mean_latency_ms": round(float(np.mean(lats_1a)), 1),
                    "p95_latency_ms": round(float(np.percentile(lats_1a, 95)), 1),
                })
                delong_1a[spec.display_name] = {
                    f"vs_{b}": _eval_mod.delong_roc_test_non_nested(yt_1a_4h[:n_m_1a], nh_pred_sub[f"prob4__{b}"].to_numpy(dtype=float)[:n_m_1a], np.clip(p4_1a, 1e-5, 1.0 - 1e-5))
                    for b in TIER1A_BASELINES
                    if f"prob4__{b}" in nh_pred_sub.columns
                }

                # Tier 1B metrics (target: admitted_from_ed -> probability of ADMITTED)
                padm_1b = np.array([float(r["answers"]["disposition_pathway"]["probabilities"].get("ADMITTED", 0.5)) for r in outs_1b], dtype=float)
                m1b = _bin_metrics(yt_1b_adm[:n_m_1b], padm_1b)
                tier1b_rows.append({
                    "cohort": "Tier1B_Isfahan_143k",
                    "n_visits": n_m_1b,
                    "model": spec.display_name,
                    "mode": mode_label,
                    **m1b,
                    "mean_latency_ms": round(float(np.mean(lats_1b)), 1),
                    "p95_latency_ms": round(float(np.percentile(lats_1b, 95)), 1),
                })
                delong_1b[spec.display_name] = {
                    f"vs_{b}": _eval_mod.delong_roc_test_non_nested(yt_1b_adm[:n_m_1b], pbase[:n_m_1b], np.clip(padm_1b, 1e-5, 1.0 - 1e-5))
                    for b, pbase in isf_baseline_probs.items()
                }
                model_statuses[mid] = {
                    "status": "ok",
                    "display_name": spec.display_name,
                    "tier1a_auroc": m1a["auroc"],
                    "tier1b_auroc": m1b["auroc"],
                    "aa_symmetry_score": sym_audit["aa_symmetry_score_0_100"],
                }
            except Exception as exc:
                logger.warning("[%s] Live run failed gracefully: %s", mid, exc)
                model_statuses[mid] = {"status": "error", "error_reason": str(exc)}
            finally:
                if adapter is not None:
                    adapter.release_local_model()

        # Append paired trained baselines to Tier 1A and Tier 1B CSV/tables
        for b in TIER1A_BASELINES:
            pcol, lcol = f"prob4__{b}", f"los__{b}"
            if pcol not in nh_pred_sub.columns:
                continue
            pb = nh_pred_sub[pcol].to_numpy(dtype=float)
            lb = nh_pred_sub[lcol].to_numpy(dtype=float)
            all_pass_b: Any = np.nan
            if f"probmed__{b}" in nh_pred_sub.columns and f"dispo__{b}" in nh_pred_sub.columns:
                all_pass_b = round(float(np.mean(((pb >= 0.5).astype(int) == yt_1a_4h) & ((nh_pred_sub[f"probmed__{b}"].to_numpy(dtype=float) >= 0.5).astype(int) == yt_1a_med) & (nh_pred_sub[f"dispo__{b}"].astype(str).to_numpy() == yt_1a_disp))), 4)
            tier1a_rows.append({
                "cohort": "Tier1A_Pooled_NHAMCS_63k",
                "n_visits": len(nh_states),
                "model": b,
                "mode": "trained_baseline",
                **_bin_metrics(yt_1a_4h, pb),
                "all_pass_visit_acc": all_pass_b,
                "mae_los_min": round(float(mean_absolute_error(yt_1a_los, lb)), 2),
                "rmse_los_min": round(float(root_mean_squared_error(yt_1a_los, lb)), 2),
                "mean_latency_ms": np.nan,
                "p95_latency_ms": np.nan,
            })

        for b, pb in isf_baseline_probs.items():
            tier1b_rows.append({
                "cohort": "Tier1B_Isfahan_143k",
                "n_visits": len(isf_states),
                "model": b,
                "mode": "trained_baseline",
                **_bin_metrics(yt_1b_adm, pb),
                "mean_latency_ms": np.nan,
                "p95_latency_ms": np.nan,
            })

        df_1a = pd.DataFrame(tier1a_rows).sort_values(["auroc", "aa_decision_score"], ascending=[False, False]).reset_index(drop=True)
        df_1b = pd.DataFrame(tier1b_rows).sort_values(["auroc", "aa_decision_score"], ascending=[False, False]).reset_index(drop=True)
        df_1a.to_csv(out_dir / "tier1a_nhamcs_200_head_to_head.csv", index=False)
        df_1b.to_csv(out_dir / "tier1b_isfahan_200_head_to_head.csv", index=False)
        (out_dir / "live_symmetry_audit.json").write_text(json.dumps(symmetry_audits, indent=2), encoding="utf-8")

        summary = {
            "n_visits_per_cohort": args.n_visits,
            "n_symmetry_visits": args.n_symmetry,
            "seed": args.seed,
            "model_statuses": model_statuses,
            "tier1a_head_to_head": df_1a.replace({np.nan: None}).to_dict(orient="records"),
            "tier1b_head_to_head": df_1b.replace({np.nan: None}).to_dict(orient="records"),
            "delong_tier1a": delong_1a,
            "delong_tier1b": delong_1b,
            "live_aa_symmetry": symmetry_audits,
            "cache_entries": cache.count(),
        }
        (out_dir / "live_system1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved live System-1 evaluation outputs to %s (cache entries: %d)", out_dir, cache.count())
    finally:
        cache.close()


if __name__ == "__main__":
    main()
