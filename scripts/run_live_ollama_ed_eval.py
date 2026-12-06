"""
run_live_ollama_ed_eval.py
--------------------------
Evaluates REAL LIVE local Ollama System-1 clinical decision models
(`ollama-slmjev-1.7b` -> `slmjev-judge-p5:latest`, `ollama-medgemma-4b` -> `alibayram/medgemma:4b`)
on:
  1. All n = 41 real PhysioNet MIMIC-IV-ED Demo v2.2 test stays.
  2. Stratified unseen-hospital real CDC NHAMCS 2022 ED test visits (up to n = 120).

Computes head-to-head AUROC, PR-AUC, Brier, 15-bin ECE, AA Decision Score,
All-Pass Visit Consistency, LOS MAE/RMSE, Sun & Xu DeLong AUROC p-values vs.
trained CatBoost/LightGBM/XGBoost/GLM/NEWS2 baselines on the exact same visits,
real wall-clock CPU latency, and real live AA-Symmetry & batch interference audits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from decision_adapters import (  # noqa: E402
    DecisionModelAdapter,
    SQLiteDecisionCache,
    run_symmetry_and_batch_interference_audit,
)

# Load 04_evaluate_tripod_ai for exact DeLong & 15-bin ECE helpers
_spec_eval = importlib.util.spec_from_file_location("ed_eval_04", _THIS_DIR / "04_evaluate_tripod_ai.py")
assert _spec_eval is not None and _spec_eval.loader is not None
_eval_mod = importlib.util.module_from_spec(_spec_eval)
sys.modules["ed_eval_04"] = _eval_mod
_spec_eval.loader.exec_module(_eval_mod)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.live_ollama")

BASELINE_COMPARE = [
    "CatBoost_NativeText",
    "LightGBM_Gamma",
    "XGBoost_AFT",
    "Log_Gamma_GLM",
    "NEWS2_RCP2017_Bedside",
]


def _stratified_sample_nhamcs(df_test: pd.DataFrame, n_target: int, seed: int = 42) -> pd.DataFrame:
    if n_target >= len(df_test):
        return df_test.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    tmp = df_test.copy()
    tmp["_stratum"] = tmp["y_exceeds_4hr"].astype(str) + "_" + tmp["acuity"].fillna(3).astype(int).astype(str)
    chosen_idx: list[int] = []
    for _, grp in tmp.groupby("_stratum", sort=True):
        k = max(1, int(round(len(grp) / len(tmp) * n_target)))
        k = min(k, len(grp))
        picked = rng.choice(grp.index.to_numpy(), size=k, replace=False)
        chosen_idx.extend(picked.tolist())
    if len(chosen_idx) > n_target:
        chosen_idx = rng.choice(np.array(chosen_idx), size=n_target, replace=False).tolist()
    elif len(chosen_idx) < n_target:
        rem = [i for i in tmp.index.tolist() if i not in set(chosen_idx)]
        extra = rng.choice(np.array(rem), size=min(len(rem), n_target - len(chosen_idx)), replace=False).tolist()
        chosen_idx.extend(extra)
    return df_test.loc[sorted(chosen_idx)].reset_index(drop=True)


def _df_to_states(feat_sub: pd.DataFrame) -> list[dict[str, Any]]:
    states = []
    for r in feat_sub.itertuples():
        states.append({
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
            "lagged_wait_min": round(float(getattr(r, "lagged_wait_min", 0.0) or 0.0), 1),
        })
    return states


def _score_live_cohort(
    adapter: DecisionModelAdapter,
    states: list[dict[str, Any]],
    label: str,
    auto_budget_after_5_sec: float | None = None,
) -> tuple[list[dict[str, Any]], list[float], int]:
    """Score visits sequentially, optionally adapting N if CPU inference exceeds speed budget."""
    outputs: list[dict[str, Any]] = []
    latencies: list[float] = []
    max_n = len(states)
    t_start = time.perf_counter()
    for idx, st in enumerate(states):
        if idx >= max_n:
            break
        res = adapter.score_visit(st)
        outputs.append(res["response"])
        latencies.append(float(res["latency_ms"]))
        if idx == 4 and auto_budget_after_5_sec is not None:
            mean_first5_sec = (time.perf_counter() - t_start) / 5.0
            if mean_first5_sec > auto_budget_after_5_sec and max_n > 60:
                logger.info("[%s | %s] Mean latency %.2fs/visit > %.1fs budget; adapting NHAMCS N from %d -> 60.", label, adapter.spec.model_id, mean_first5_sec, auto_budget_after_5_sec, max_n)
                max_n = 60
        if (idx + 1) % 15 == 0 or (idx + 1) == max_n:
            logger.info("[%s | %s] Scored %d/%d visits (mean %.1f ms/visit)", label, adapter.spec.model_id, idx + 1, max_n, float(np.mean(latencies)))
    p4_arr = np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in outputs], dtype=float)
    logger.info(
        "[%s | %s] p4 stats -> mean=%.4f std=%.4f unique=%d (min=%.3f max=%.3f)",
        label, adapter.spec.model_id, float(np.mean(p4_arr)), float(np.std(p4_arr)),
        int(len(np.unique(np.round(p4_arr, 4)))), float(np.min(p4_arr)), float(np.max(p4_arr)),
    )
    return outputs, latencies, len(outputs)


def _evaluate_paired_metrics(
    test_merged_slice: pd.DataFrame,
    live_outputs_by_model: dict[str, tuple[list[dict[str, Any]], list[float]]],
    cohort_name: str,
) -> pd.DataFrame:
    yt4 = test_merged_slice["y_exceeds_4hr"].to_numpy(dtype=int)
    ymed = test_merged_slice["y_requires_med"].to_numpy(dtype=int)
    ylos = test_merged_slice["y_los_min"].to_numpy(dtype=float)
    ydispo = test_merged_slice["y_competing_dispo"].astype(str).to_numpy()

    rows: list[dict[str, Any]] = []
    prob_lookup: dict[str, np.ndarray] = {}

    # 1. Live Ollama models
    for display_name, (outs, lats) in live_outputs_by_model.items():
        n = len(outs)
        sub_y4, sub_ymed, sub_ylos, sub_ydispo = yt4[:n], ymed[:n], ylos[:n], ydispo[:n]
        p4 = np.clip(np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in outs]), 1e-5, 1.0 - 1e-5)
        pmed = np.array([float(r["answers"]["requires_ed_medication"]["value"]) for r in outs])
        pred_los = np.array([float(r["answers"]["los_severity_band"]["implied_los_min"]) for r in outs])
        pred_dispo = np.array([str(r["answers"]["disposition_pathway"]["choice"]) for r in outs])
        prob_lookup[display_name] = p4

        acc4 = float(accuracy_score(sub_y4, p4 >= 0.5))
        brier = float(brier_score_loss(sub_y4, p4))
        all_pass = float(np.mean(((p4 >= 0.5).astype(int) == sub_y4) & ((pmed >= 0.5).astype(int) == sub_ymed) & (pred_dispo == sub_ydispo)))
        rows.append({
            "cohort": cohort_name,
            "n_visits": n,
            "model": display_name,
            "mode": "live_ollama",
            "auroc": round(float(roc_auc_score(sub_y4, p4)), 4),
            "pr_auc": round(float(average_precision_score(sub_y4, p4)), 4),
            "brier": round(brier, 4),
            "ece_15bin": round(float(_eval_mod.compute_ece(sub_y4, p4, n_bins=15)), 4),
            "aa_decision_score": round(float(50.0 * (1.0 + acc4 - brier)), 2),
            "all_pass_visit_acc": round(all_pass, 4),
            "mae_los_min": round(float(mean_absolute_error(sub_ylos, pred_los)), 2),
            "rmse_los_min": round(float(root_mean_squared_error(sub_ylos, pred_los)), 2),
            "mean_latency_ms": round(float(np.mean(lats)), 1),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 1),
        })

    # 2. Trained baselines on the full slice (`test_merged_slice`)
    n_full = len(test_merged_slice)
    for b_name in BASELINE_COMPARE:
        pcol, lcol = f"prob4__{b_name}", f"los__{b_name}"
        if pcol not in test_merged_slice.columns:
            continue
        pb = np.clip(test_merged_slice[pcol].to_numpy(dtype=float), 1e-5, 1.0 - 1e-5)
        lb = test_merged_slice[lcol].to_numpy(dtype=float)
        prob_lookup[b_name] = pb
        accb = float(accuracy_score(yt4, pb >= 0.5))
        brierb = float(brier_score_loss(yt4, pb))
        all_pass_b: Any = np.nan
        if f"probmed__{b_name}" in test_merged_slice.columns and f"dispo__{b_name}" in test_merged_slice.columns:
            pm = test_merged_slice[f"probmed__{b_name}"].to_numpy(dtype=float)
            pdsp = test_merged_slice[f"dispo__{b_name}"].astype(str).to_numpy()
            all_pass_b = round(float(np.mean(((pb >= 0.5).astype(int) == yt4) & ((pm >= 0.5).astype(int) == ymed) & (pdsp == ydispo))), 4)
        rows.append({
            "cohort": cohort_name,
            "n_visits": n_full,
            "model": b_name,
            "mode": "trained_baseline",
            "auroc": round(float(roc_auc_score(yt4, pb)), 4),
            "pr_auc": round(float(average_precision_score(yt4, pb)), 4),
            "brier": round(brierb, 4),
            "ece_15bin": round(float(_eval_mod.compute_ece(yt4, pb, n_bins=15)), 4),
            "aa_decision_score": round(float(50.0 * (1.0 + accb - brierb)), 2),
            "all_pass_visit_acc": all_pass_b,
            "mae_los_min": round(float(mean_absolute_error(ylos, lb)), 2),
            "rmse_los_min": round(float(root_mean_squared_error(ylos, lb)), 2),
            "mean_latency_ms": np.nan,
            "p95_latency_ms": np.nan,
        })

    return pd.DataFrame(rows).sort_values(["auroc", "aa_decision_score"], ascending=[False, False]).reset_index(drop=True)


def _paired_delong_comparisons(
    test_merged_slice: pd.DataFrame,
    live_outputs_by_model: dict[str, tuple[list[dict[str, Any]], list[float]]],
) -> dict[str, Any]:
    yt4 = test_merged_slice["y_exceeds_4hr"].to_numpy(dtype=int)
    results: dict[str, Any] = {}
    for display_name, (outs, _) in live_outputs_by_model.items():
        n = len(outs)
        p_live = np.clip(np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in outs]), 1e-5, 1.0 - 1e-5)
        y_sub = yt4[:n]
        results[display_name] = {}
        for b_name in ("CatBoost_NativeText", "Log_Gamma_GLM", "NEWS2_RCP2017_Bedside"):
            pcol = f"prob4__{b_name}"
            if pcol in test_merged_slice.columns:
                p_base = np.clip(test_merged_slice[pcol].to_numpy(dtype=float)[:n], 1e-5, 1.0 - 1e-5)
                results[display_name][f"vs_{b_name}"] = _eval_mod.delong_roc_test_non_nested(y_sub, p_base, p_live)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Local Ollama ED Evaluation")
    parser.add_argument("--nhamcs-run-dir", type=str, default="artifacts/nhamcs_2022_calibrated_run")
    parser.add_argument("--nhamcs-features", type=str, default="data/processed/nhamcs_2022_ed/nhamcs_2022_benchmark_features.parquet")
    parser.add_argument("--mimic-run-dir", type=str, default="artifacts/mimic_demo_v22_run")
    parser.add_argument("--mimic-features", type=str, default="data/processed/mimic_demo_v22/mimic_ed_benchmark_features.parquet")
    parser.add_argument("--output-dir", type=str, default="artifacts/live_ollama_ed_eval")
    parser.add_argument("--nhamcs-n-slmjev", type=int, default=120)
    parser.add_argument("--nhamcs-n-medgemma", type=int, default=120)
    parser.add_argument("--sym-mimic-n", type=int, default=10)
    parser.add_argument("--sym-nhamcs-n", type=int, default=12)
    parser.add_argument("--auto-budget-medgemma-sec", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = SQLiteDecisionCache(out_dir / "live_ollama_cache.sqlite")

    try:
        slm_adapter = DecisionModelAdapter("ollama-slmjev-1.7b", mode="live", cache=cache, timeout_sec=90.0)
        med_adapter = DecisionModelAdapter("ollama-medgemma-4b", mode="live", cache=cache, timeout_sec=120.0)

        # ---- Cohort 1: MIMIC-IV-ED Demo v2.2 (all 41 real test stays) ----
        mimic_test_pred = pd.read_parquet(Path(args.mimic_run_dir) / "merged_predictions" / "test_predictions.parquet")
        mimic_feat = pd.read_parquet(args.mimic_features)
        mimic_slice = mimic_feat[mimic_feat["stay_id"].isin(mimic_test_pred["stay_id"])].copy()
        mimic_slice["queue_length_t0"] = 4.0
        mimic_slice["lagged_wait_min"] = 18.0
        mimic_slice = mimic_test_pred[["stay_id"]].merge(mimic_slice, on="stay_id", how="left")
        mimic_states = _df_to_states(mimic_slice)

        logger.info("Starting live Ollama evaluation on MIMIC-IV-ED Demo v2.2 (n=%d)...", len(mimic_states))
        mimic_slm_out, mimic_slm_lat, _ = _score_live_cohort(slm_adapter, mimic_states, "MIMIC-Demo")
        mimic_med_out, mimic_med_lat, _ = _score_live_cohort(med_adapter, mimic_states, "MIMIC-Demo")
        mimic_live_map = {
            slm_adapter.spec.display_name: (mimic_slm_out, mimic_slm_lat),
            med_adapter.spec.display_name: (mimic_med_out, mimic_med_lat),
        }
        mimic_h2h = _evaluate_paired_metrics(mimic_test_pred, mimic_live_map, "MIMIC_IV_ED_Demo_v2.2")
        mimic_h2h.to_csv(out_dir / "mimic_demo_41_head_to_head.csv", index=False)
        mimic_delong = _paired_delong_comparisons(mimic_test_pred, mimic_live_map)

        # ---- Cohort 2: Stratified CDC NHAMCS 2022 unseen-hospital test visits ----
        nh_test_pred = pd.read_parquet(Path(args.nhamcs_run_dir) / "merged_predictions" / "test_predictions.parquet")
        nh_feat = pd.read_parquet(args.nhamcs_features)
        nh_max = max(args.nhamcs_n_slmjev, args.nhamcs_n_medgemma)
        nh_pred_sub = _stratified_sample_nhamcs(nh_test_pred, nh_max, seed=args.seed)
        nh_slice = nh_pred_sub[["stay_id"]].merge(nh_feat, on="stay_id", how="left")
        nh_slice["queue_length_t0"] = (nh_pred_sub["congestion_decile"].to_numpy(dtype=float) - 1.0) * 1.5
        nh_slice["lagged_wait_min"] = 6.0 + nh_slice["queue_length_t0"] * 2.5
        nh_states = _df_to_states(nh_slice)

        logger.info("Starting live Ollama evaluation on CDC NHAMCS 2022 ED (slmjev n=%d, medgemma up to n=%d)...", args.nhamcs_n_slmjev, args.nhamcs_n_medgemma)
        nh_slm_out, nh_slm_lat, n_slm = _score_live_cohort(slm_adapter, nh_states[: args.nhamcs_n_slmjev], "NHAMCS-2022")
        nh_med_out, nh_med_lat, n_med = _score_live_cohort(
            med_adapter,
            nh_states[: args.nhamcs_n_medgemma],
            "NHAMCS-2022",
            auto_budget_after_5_sec=args.auto_budget_medgemma_sec,
        )
        nh_live_map = {
            slm_adapter.spec.display_name: (nh_slm_out, nh_slm_lat),
            med_adapter.spec.display_name: (nh_med_out, nh_med_lat),
        }
        nh_h2h = _evaluate_paired_metrics(nh_pred_sub, nh_live_map, "CDC_NHAMCS_2022_ED")
        nh_h2h.to_csv(out_dir / "nhamcs_head_to_head.csv", index=False)
        nh_delong = _paired_delong_comparisons(nh_pred_sub, nh_live_map)

        # ---- Live AA-Symmetry & Batch Interference Audits ----
        n_sym_m = min(len(mimic_states), args.sym_mimic_n)
        n_sym_n = min(len(nh_states), args.sym_nhamcs_n)
        logger.info("Running live AA-Symmetry audits (MIMIC n=%d, NHAMCS n=%d, n_repeats=2)...", n_sym_m, n_sym_n)
        sym_audits = {
            f"mimic_demo_n{n_sym_m}": [
                run_symmetry_and_batch_interference_audit(slm_adapter, mimic_states[:n_sym_m], n_repeats=2),
                run_symmetry_and_batch_interference_audit(med_adapter, mimic_states[:n_sym_m], n_repeats=2),
            ],
            f"nhamcs_2022_n{n_sym_n}": [
                run_symmetry_and_batch_interference_audit(slm_adapter, nh_states[:n_sym_n], n_repeats=2),
                run_symmetry_and_batch_interference_audit(med_adapter, nh_states[:n_sym_n], n_repeats=2),
            ],
        }
        (out_dir / "live_symmetry_audit.json").write_text(json.dumps(sym_audits, indent=2), encoding="utf-8")

        summary = {
            "status": "ok",
            "models": ["slmjev-judge-p5:latest", "alibayram/medgemma:4b"],
            "mimic_demo_n": len(mimic_states),
            "nhamcs_counts": {"slmjev": n_slm, "medgemma": n_med},
            "mimic_head_to_head": mimic_h2h.to_dict(orient="records"),
            "nhamcs_head_to_head": nh_h2h.to_dict(orient="records"),
            "delong_tests": {"mimic_demo": mimic_delong, "nhamcs_2022": nh_delong},
            "live_symmetry_audits": sym_audits,
        }
        (out_dir / "live_ollama_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Live Ollama evaluation complete -> %s", out_dir / "live_ollama_summary.json")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
