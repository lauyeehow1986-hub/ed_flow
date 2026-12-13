"""
run_live_cross_cohort_parity.py
-------------------------------
Executes the 12 missing live System-1 & Ollama LLM evaluations to give complete
cross-cohort 6-model parity (`verdict-1.4-151m`, `liquid-d1-omni-600m`,
`openjev-qwen3.5-2b`, `ollama-medgemma2-e4b`, `ollama-medgemma-4b`,
`ollama-slmjev-1.7b`) across all 4 benchmark cohorts:

  Phase A (Local RTX 4060 GPU HF -> `verdict-1.4-151m`, `liquid-d1-omni-600m`, `openjev-qwen3.5-2b`):
    - `MIMIC_IV_ED_Demo_v2.2` (n = 41)
    - `CDC_NHAMCS_2022` (n = 200 stratified)

  Phase B (Local Ollama):
    - `ollama-medgemma2-e4b` on `MIMIC_IV_ED_Demo_v2.2` (n = 41) & `CDC_NHAMCS_2022` (n = 100)
    - `ollama-slmjev-1.7b` on `Tier1A_Pooled_NHAMCS_63k` (n = 100) & `Tier1B_Isfahan_143k` (n = 100)
    - `ollama-medgemma-4b` on `Tier1A_Pooled_NHAMCS_63k` (n = 100) & `Tier1B_Isfahan_143k` (n = 100)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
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
logger = logging.getLogger("ed_bench.live_cross_cohort")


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
    else:
        feat_sub["queue_length_t0"] = 0.0
    states = [_row_to_nhamcs_state(r) for r in feat_sub.itertuples()]
    return {
        "pred_sub": pred_sub,
        "states": states,
        "y_4h": pred_sub["y_exceeds_4hr"].to_numpy(dtype=int),
        "y_med": pred_sub["y_requires_med"].to_numpy(dtype=int),
        "y_los": pred_sub["y_los_min"].to_numpy(dtype=float),
        "y_disp": pred_sub["y_competing_dispo"].astype(str).to_numpy(),
    }


def _stop_ollama_model(upstream_name: str) -> None:
    try:
        subprocess.run(["ollama", "stop", upstream_name], capture_output=True, text=True, check=False, timeout=20)
    except Exception as exc:
        logger.warning("ollama stop %s ignored: %s", upstream_name, exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete 6-Model Live Cross-Cohort Parity Evaluation")
    parser.add_argument("--output-dir", type=str, default="artifacts/live_cross_cohort_parity")
    parser.add_argument("--n-visits", type=int, default=200)
    parser.add_argument("--ollama-max-visits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _load_local_dotenv()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = SQLiteDecisionCache(out_dir / "live_cross_cohort_cache.sqlite")

    rows: list[dict[str, Any]] = []
    delong_map: dict[str, dict[str, Any]] = {}
    statuses: dict[str, Any] = {}

    def _flush() -> None:
        df_out = pd.DataFrame(rows)
        df_out.to_csv(out_dir / "live_cross_cohort_leaderboard.csv", index=False)
        summary = {
            "status": "ok",
            "seed": args.seed,
            "model_cohort_statuses": statuses,
            "leaderboard": df_out.replace({np.nan: None}).to_dict(orient="records"),
            "delong_vs_catboost": delong_map,
            "cache_entries": cache.count(),
        }
        (out_dir / "live_cross_cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        mimic = _load_los_cohort(
            Path("artifacts/mimic_demo_v22_run"),
            Path("data/processed/mimic_demo_v22/mimic_ed_benchmark_features.parquet"),
            args.n_visits,
            args.seed,
        )
        nh22 = _load_los_cohort(
            Path("artifacts/nhamcs_2022_calibrated_run"),
            Path("data/processed/nhamcs_2022_ed/nhamcs_2022_benchmark_features.parquet"),
            args.n_visits,
            args.seed,
        )
        nh63 = _load_los_cohort(
            Path("artifacts/nhamcs_2019_2022_pooled_run"),
            Path("data/processed/nhamcs_2019_2022_pooled/nhamcs_pooled_benchmark_features.parquet"),
            args.n_visits,
            args.seed,
        )

        isf_df = pd.read_parquet("data/processed/isfahan_143k_ed/isfahan_143k_benchmark_features.parquet")
        isf_test_all = isf_df[isf_df["split"] == "test"].reset_index(drop=True)
        isf_sub = _stratified_sample(isf_test_all, "admitted_from_ed", args.n_visits, seed=args.seed)
        isf_states = [_row_to_isfahan_state(r) for r in isf_sub.itertuples()]
        isf_y_adm = isf_sub["admitted_from_ed"].to_numpy(dtype=int)
        isf_baseline_probs = _train_isfahan_baselines(isf_df, isf_sub, seed=args.seed)

        cohort_los_data = {
            "MIMIC_IV_ED_Demo_v2.2": mimic,
            "CDC_NHAMCS_2022": nh22,
            "Tier1A_Pooled_NHAMCS_63k": nh63,
        }

        plan_tasks: list[tuple[str, list[str]]] = [
            ("verdict-1.4-151m", ["MIMIC_IV_ED_Demo_v2.2", "CDC_NHAMCS_2022"]),
            ("liquid-d1-omni-600m", ["MIMIC_IV_ED_Demo_v2.2", "CDC_NHAMCS_2022"]),
            ("openjev-qwen3.5-2b", ["MIMIC_IV_ED_Demo_v2.2", "CDC_NHAMCS_2022"]),
            ("ollama-medgemma2-e4b", ["MIMIC_IV_ED_Demo_v2.2", "CDC_NHAMCS_2022"]),
            ("ollama-slmjev-1.7b", ["Tier1A_Pooled_NHAMCS_63k", "Tier1B_Isfahan_143k"]),
            ("ollama-medgemma-4b", ["Tier1A_Pooled_NHAMCS_63k", "Tier1B_Isfahan_143k"]),
        ]

        for mid, target_cohorts in plan_tasks:
            spec = DECISION_MODEL_REGISTRY[mid]
            is_ollama = spec.protocol == "ollama_local"
            base_url = spec.default_base_url if is_ollama else f"hf://{mid}"
            mode_label = "live_ollama" if is_ollama else "live_gpu_hf"
            timeout_s = 180.0 if is_ollama else 60.0
            adapter: DecisionModelAdapter | None = None
            try:
                adapter = DecisionModelAdapter(mid, mode="live", cache=cache, base_url=base_url, timeout_sec=timeout_s)
                for cname in target_cohorts:
                    key = f"{cname}::{spec.display_name}"
                    try:
                        if cname == "Tier1B_Isfahan_143k":
                            n_m = min(len(isf_states), args.ollama_max_visits) if is_ollama else len(isf_states)
                            outs, lats = _score_states(adapter, isf_states[:n_m], f"{cname}-{mid}")
                            padm = np.array([float(r["answers"]["disposition_pathway"]["probabilities"].get("ADMITTED", 0.5)) for r in outs], dtype=float)
                            metrics = _bin_metrics(isf_y_adm[:n_m], padm)
                            row = {
                                "cohort": cname,
                                "n_visits": n_m,
                                "model": spec.display_name,
                                "mode": mode_label,
                                **metrics,
                                "all_pass_visit_acc": None,
                                "mae_los_min": None,
                                "rmse_los_min": None,
                                "mean_latency_ms": round(float(np.mean(lats)), 1),
                                "p95_latency_ms": round(float(np.percentile(lats, 95)), 1),
                            }
                            rows.append(row)
                            delong_map.setdefault(cname, {})[spec.display_name] = {
                                f"vs_{b}": _eval_mod.delong_roc_test_non_nested(isf_y_adm[:n_m], pbase[:n_m], np.clip(padm, 1e-5, 1.0 - 1e-5))
                                for b, pbase in isf_baseline_probs.items()
                            }
                            statuses[key] = {"status": "ok", "n_visits": n_m, "auroc": row["auroc"]}
                        else:
                            cdata = cohort_los_data[cname]
                            states = cdata["states"]
                            n_m = min(len(states), args.ollama_max_visits) if is_ollama else len(states)
                            outs, lats = _score_states(adapter, states[:n_m], f"{cname}-{mid}")
                            p4 = np.array([float(r["answers"]["exceeds_4hr_stay"]["normalized_p_exceeds_4hr"]) for r in outs], dtype=float)
                            pmed = np.array([float(r["answers"]["requires_ed_medication"]["value"]) for r in outs], dtype=float)
                            pdisp = np.array([str(r["answers"]["disposition_pathway"]["choice"]) for r in outs])
                            plos = np.array([
                                float(r["answers"]["los_minutes_estimate"]["number"] if "los_minutes_estimate" in r["answers"] else r["answers"]["los_severity_band"]["implied_los_min"])
                                for r in outs
                            ], dtype=float)
                            y4, ymed, ylos, ydisp = cdata["y_4h"][:n_m], cdata["y_med"][:n_m], cdata["y_los"][:n_m], cdata["y_disp"][:n_m]
                            metrics = _bin_metrics(y4, p4)
                            all_pass = float(np.mean(((p4 >= 0.5).astype(int) == y4) & ((pmed >= 0.5).astype(int) == ymed) & (pdisp == ydisp)))
                            row = {
                                "cohort": cname,
                                "n_visits": n_m,
                                "model": spec.display_name,
                                "mode": mode_label,
                                **metrics,
                                "all_pass_visit_acc": round(all_pass, 4),
                                "mae_los_min": round(float(mean_absolute_error(ylos, plos)), 2),
                                "rmse_los_min": round(float(root_mean_squared_error(ylos, plos)), 2),
                                "mean_latency_ms": round(float(np.mean(lats)), 1),
                                "p95_latency_ms": round(float(np.percentile(lats, 95)), 1),
                            }
                            rows.append(row)
                            pred_sub = cdata["pred_sub"]
                            delong_map.setdefault(cname, {})[spec.display_name] = {
                                f"vs_{b}": _eval_mod.delong_roc_test_non_nested(y4, pred_sub[f"prob4__{b}"].to_numpy(dtype=float)[:n_m], np.clip(p4, 1e-5, 1.0 - 1e-5))
                                for b in TIER1A_BASELINES
                                if f"prob4__{b}" in pred_sub.columns
                            }
                            statuses[key] = {"status": "ok", "n_visits": n_m, "auroc": row["auroc"]}
                    except Exception as inner_exc:
                        logger.warning("[%s | %s] failed gracefully: %s", cname, mid, inner_exc)
                        statuses[key] = {"status": "error", "error": str(inner_exc)}
                    _flush()
            finally:
                if adapter is not None:
                    adapter.release_local_model()
                if is_ollama:
                    _stop_ollama_model(spec.upstream_model_name)

        logger.info("Completed cross-cohort live parity (%d cache entries)", cache.count())
    finally:
        cache.close()


if __name__ == "__main__":
    main()
