"""
run_live_liquid_d13_eval.py
---------------------------
Executes a live, zero-mock evaluation of Liquid AI's hosted `d1.3-ultra`
(`liquid-d1.3-ultra`) across all 4 de-identified benchmark cohorts plus
AA-Symmetry & batch interference testing, native `p10-p90` interval coverage,
explicit abstention telemetry, and Sun & Xu DeLong comparison vs trained baselines.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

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
from run_live_system1_eval import (  # noqa: E402
    TIER1A_BASELINES,
    _bin_metrics,
    _row_to_isfahan_state,
    _row_to_nhamcs_state,
    _score_states,
    _stratified_sample,
    _train_isfahan_baselines,
)

_spec_eval = importlib.util.spec_from_file_location("ed_eval_04", _THIS_DIR / "04_evaluate_tripod_ai.py")
assert _spec_eval is not None and _spec_eval.loader is not None
_eval_mod = importlib.util.module_from_spec(_spec_eval)
sys.modules["ed_eval_04"] = _eval_mod
_spec_eval.loader.exec_module(_eval_mod)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.live_liquid_d13")


def _clean_json_state(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in state.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            out[k] = None
        else:
            out[k] = v
    return out


def _load_los_cohort(run_dir: Path, feat_path: Path, n_visits: int, seed: int) -> dict[str, Any]:
    pred_df = pd.read_parquet(run_dir / "merged_predictions" / "test_predictions.parquet")
    feat_df = pd.read_parquet(feat_path)
    joined = pred_df[["stay_id", "y_exceeds_4hr"]].merge(feat_df[["stay_id", "acuity"]], on="stay_id", how="left")
    if n_visits >= len(joined):
        sampled_ids = pred_df["stay_id"].to_numpy()
    else:
        sampled_ids = _stratified_sample(joined, "y_exceeds_4hr", n_visits, seed=seed)["stay_id"].to_numpy()
    pred_sub = pred_df.set_index("stay_id").loc[sampled_ids].reset_index()
    feat_sub = feat_df.set_index("stay_id").loc[sampled_ids].reset_index()
    if "congestion_decile" in pred_sub.columns:
        feat_sub["queue_length_t0"] = (pred_sub["congestion_decile"].to_numpy(dtype=float) - 1.0) * 1.5
        cong_decile = pred_sub["congestion_decile"].to_numpy(dtype=int)
    else:
        feat_sub["queue_length_t0"] = 0.0
        cong_decile = np.ones(len(pred_sub), dtype=int)
    states = [_clean_json_state(_row_to_nhamcs_state(r)) for r in feat_sub.itertuples()]
    return {
        "pred_sub": pred_sub,
        "states": states,
        "congestion_decile": cong_decile,
        "y_4h": pred_sub["y_exceeds_4hr"].to_numpy(dtype=int),
        "y_med": pred_sub["y_requires_med"].to_numpy(dtype=int),
        "y_los": pred_sub["y_los_min"].to_numpy(dtype=float),
        "y_disp": pred_sub["y_competing_dispo"].astype(str).to_numpy(),
    }


def _extract_usage(outs: list[dict[str, Any]]) -> dict[str, Any]:
    total_tokens = 0
    total_cost = 0.0
    for r in outs:
        u = r.get("usage") or {}
        total_tokens += int(u.get("input_tokens", 0) or 0)
        total_cost += float(u.get("cost", 0.0) or 0.0)
    return {"input_tokens": total_tokens, "cost_usd": round(total_cost, 6)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Liquid AI d1.3-ultra Benchmark Across All 4 Cohorts + Symmetry")
    parser.add_argument("--model-id", type=str, default="liquid-d1.3-ultra")
    parser.add_argument("--output-dir", type=str, default="artifacts/live_liquid_d13_eval")
    parser.add_argument("--n-visits", type=int, default=200)
    parser.add_argument("--n-symmetry", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _load_local_dotenv()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = SQLiteDecisionCache(out_dir / "live_liquid_d13_cache.sqlite")

    spec = DECISION_MODEL_REGISTRY[args.model_id]
    rows: list[dict[str, Any]] = []
    delong_map: dict[str, Any] = {}
    usage_by_cohort: dict[str, Any] = {}
    symmetry_audit: dict[str, Any] = {}

    def _flush() -> None:
        df_out = pd.DataFrame(rows)
        df_out.to_csv(out_dir / "live_liquid_d13_leaderboard.csv", index=False)
        summary = {
            "status": "ok",
            "model_id": args.model_id,
            "display_name": spec.display_name,
            "upstream_model": spec.upstream_model_name,
            "seed": args.seed,
            "leaderboard": df_out.replace({np.nan: None}).to_dict(orient="records"),
            "delong_vs_baselines": delong_map,
            "symmetry_audit": symmetry_audit,
            "usage_by_cohort": usage_by_cohort,
            "cache_entries": cache.count(),
        }
        (out_dir / "live_liquid_d13_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        adapter = DecisionModelAdapter(args.model_id, mode="live", cache=cache, timeout_sec=60.0)

        nh63 = _load_los_cohort(
            Path("artifacts/nhamcs_2019_2022_pooled_run"),
            Path("data/processed/nhamcs_2019_2022_pooled/nhamcs_pooled_benchmark_features.parquet"),
            args.n_visits,
            args.seed,
        )
        nh22 = _load_los_cohort(
            Path("artifacts/nhamcs_2022_calibrated_run"),
            Path("data/processed/nhamcs_2022_ed/nhamcs_2022_benchmark_features.parquet"),
            args.n_visits,
            args.seed,
        )
        mimic = _load_los_cohort(
            Path("artifacts/mimic_demo_v22_run"),
            Path("data/processed/mimic_demo_v22/mimic_ed_benchmark_features.parquet"),
            args.n_visits,
            args.seed,
        )

        isf_df = pd.read_parquet("data/processed/isfahan_143k_ed/isfahan_143k_benchmark_features.parquet")
        isf_test_all = isf_df[isf_df["split"] == "test"].reset_index(drop=True)
        isf_sub = _stratified_sample(isf_test_all, "admitted_from_ed", args.n_visits, seed=args.seed)
        isf_states = [_clean_json_state(_row_to_isfahan_state(r)) for r in isf_sub.itertuples()]
        isf_y_adm = isf_sub["admitted_from_ed"].to_numpy(dtype=int)
        isf_baseline_probs = _train_isfahan_baselines(isf_df, isf_sub, seed=args.seed)

        los_cohorts = [
            ("Tier1A_Pooled_NHAMCS_63k", nh63),
            ("CDC_NHAMCS_2022", nh22),
            ("MIMIC_IV_ED_Demo_v2.2", mimic),
        ]

        for cname, cdata in los_cohorts:
            states = cdata["states"]
            n_m = len(states)
            logger.info("Scoring %s on %s (n=%d)...", spec.upstream_model_name, cname, n_m)
            outs, lats = _score_states(adapter, states, f"{cname}-{args.model_id}")
            p4 = np.array([float(r["answers"]["exceeds_4hr_stay"]["normalized_p_exceeds_4hr"]) for r in outs], dtype=float)
            pmed = np.array([float(r["answers"]["requires_ed_medication"]["value"]) for r in outs], dtype=float)
            pdisp = np.array([str(r["answers"]["disposition_pathway"]["choice"]) for r in outs])
            abst = np.array([bool(r["answers"]["disposition_pathway"].get("abstained", False)) for r in outs], dtype=bool)
            plos = np.array([float(r["answers"]["los_minutes_estimate"]["number"]) for r in outs], dtype=float)
            ivs = np.array([r["answers"]["los_minutes_estimate"]["interval"] for r in outs], dtype=float)

            y4, ymed, ylos, ydisp = cdata["y_4h"], cdata["y_med"], cdata["y_los"], cdata["y_disp"]
            cong = cdata["congestion_decile"]
            metrics = _bin_metrics(y4, p4)
            all_pass = float(np.mean(((p4 >= 0.5).astype(int) == y4) & ((pmed >= 0.5).astype(int) == ymed) & (pdisp == ydisp)))
            in_iv = (ylos >= ivs[:, 0]) & (ylos <= ivs[:, 1])
            d10_mask = cong == 10
            cov_all = float(np.mean(in_iv))
            cov_d10 = float(np.mean(in_iv[d10_mask])) if np.any(d10_mask) else None
            width_all = float(np.mean(ivs[:, 1] - ivs[:, 0]))

            row = {
                "cohort": cname,
                "n_visits": n_m,
                "model": spec.display_name,
                "mode": "live_api",
                **metrics,
                "all_pass_visit_acc": round(all_pass, 4),
                "mae_los_min": round(float(mean_absolute_error(ylos, plos)), 2),
                "rmse_los_min": round(float(root_mean_squared_error(ylos, plos)), 2),
                "native_interval_coverage_all": round(cov_all, 4),
                "native_interval_coverage_surge_d10": round(cov_d10, 4) if cov_d10 is not None else None,
                "native_interval_mean_width_min": round(width_all, 2),
                "abstain_rate": round(float(np.mean(abst)), 4),
                "mean_latency_ms": round(float(np.mean(lats)), 1),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 1),
            }
            rows.append(row)
            usage_by_cohort[cname] = _extract_usage(outs)
            pred_sub = cdata["pred_sub"]
            delong_map[cname] = {
                f"vs_{b}": _eval_mod.delong_roc_test_non_nested(y4, pred_sub[f"prob4__{b}"].to_numpy(dtype=float), np.clip(p4, 1e-5, 1.0 - 1e-5))
                for b in TIER1A_BASELINES
                if f"prob4__{b}" in pred_sub.columns
            }
            _flush()

        # Cohort 4: Tier 1B Isfahan 143k Admission
        logger.info("Scoring %s on Tier1B_Isfahan_143k (n=%d)...", spec.upstream_model_name, len(isf_states))
        outs_isf, lats_isf = _score_states(adapter, isf_states, f"Tier1B_Isfahan_143k-{args.model_id}")
        padm = np.array([float(r["answers"]["disposition_pathway"]["probabilities"].get("ADMITTED", 0.5)) for r in outs_isf], dtype=float)
        abst_isf = np.array([bool(r["answers"]["disposition_pathway"].get("abstained", False)) for r in outs_isf], dtype=bool)
        metrics_isf = _bin_metrics(isf_y_adm, padm)
        rows.append({
            "cohort": "Tier1B_Isfahan_143k",
            "n_visits": len(isf_states),
            "model": spec.display_name,
            "mode": "live_api",
            **metrics_isf,
            "all_pass_visit_acc": None,
            "mae_los_min": None,
            "rmse_los_min": None,
            "native_interval_coverage_all": None,
            "native_interval_coverage_surge_d10": None,
            "native_interval_mean_width_min": None,
            "abstain_rate": round(float(np.mean(abst_isf)), 4),
            "mean_latency_ms": round(float(np.mean(lats_isf)), 1),
            "p95_latency_ms": round(float(np.percentile(lats_isf, 95)), 1),
        })
        usage_by_cohort["Tier1B_Isfahan_143k"] = _extract_usage(outs_isf)
        delong_map["Tier1B_Isfahan_143k"] = {
            f"vs_{b}": _eval_mod.delong_roc_test_non_nested(isf_y_adm, pbase, np.clip(padm, 1e-5, 1.0 - 1e-5))
            for b, pbase in isf_baseline_probs.items()
        }
        _flush()

        # AA-Symmetry & Batch Interference Audit on NHAMCS (n = 20)
        logger.info("Running AA-Symmetry & batch interference audit on %s (n=%d, 3 repeats)...", spec.upstream_model_name, args.n_symmetry)
        symmetry_audit = run_symmetry_and_batch_interference_audit(adapter, nh63["states"][: args.n_symmetry], n_repeats=3)
        _flush()

        logger.info("Completed live Liquid d1.3-ultra benchmark (%d cache entries)", cache.count())
    finally:
        cache.close()


if __name__ == "__main__":
    main()
