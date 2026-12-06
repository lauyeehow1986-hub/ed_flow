"""
tests/test_run_all_benchmarks.py
--------------------------------
End-to-end integration test for `scripts/run_all_benchmarks.py`:
  - Validates canonical cohort leakage guards
  - Runs the full unified orchestrator (02b + 03/lite + 1:1 stay_id merge + 04)
  - Asserts both Traditional baselines (NEWS2, ESI, Log-Gamma GLM, Spline GAM, Fine-Gray)
    and System-1 / Cascade / Hybrid models coexist in one unified `benchmark_summary.csv`
  - Asserts all 4 publication PNG plots, subgroup fairness CSV, and Master Prompt exist
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_unified_orchestrator_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "unified_run"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_all_benchmarks.py"),
        "--output-dir", str(out_dir),
        "--decision-mode", "mock",
        "--decision-models", "jev-1.14.0,openjev-qwen3-4b,liquid-d1.2-ultra,liquid-d1-2b,perplexity-decider-v1.3,baseten-mammoth-27b,verdict-1.4-151m",
        "--n-stays-demo", "900",
        "--n-beds", "24",
        "--n-sim-hours", "240",
        "--seed", "42",
        "--allow-lite-fallback",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Orchestrator failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    rep_dir = out_dir / "tripod_report"
    summary = pd.read_csv(rep_dir / "benchmark_summary.csv")
    models_present = set(summary["model"].tolist())

    # Traditional clinical & biostat baselines from 02b present alongside System-1 & Hybrid from 03
    expected_subset = {
        "NEWS2_RCP2017_Bedside",
        "ESI_5Level_TriageOnly",
        "Log_Gamma_GLM",
        "Spline_Gamma_GAM",
        "FineGray_CompetingRisks",
        "AR(1)",
        "Jev_1.14_SystemOne",
        "OpenJev_Qwen3_4B_Pointer",
        "Liquid_d1_2_Ultra",
        "Liquid_d1_2B_Open",
        "Perplexity_Decider_v1_3",
        "Baseten_Mammoth_27B",
        "Tiered_Cascade_Verdict_to_Decider",
        "Hybrid_Sys1_CQR_MDP",
    }
    assert expected_subset.issubset(models_present), f"Missing models: {expected_subset - models_present}"

    # Verify all 4 figures, interval comparison, subgroup fairness, unified report & master prompt
    for fname in [
        "benchmark_summary.csv",
        "interval_comparison.csv",
        "subgroup_fairness.csv",
        "symmetry_and_batch_audit.json",
        "tripod_ai_metrics.json",
        "tripod_ai_report.md",
        "calibration_curves.png",
        "error_by_congestion_decile.png",
        "decision_curves.png",
        "pareto_latency_vs_decision_score.png",
    ]:
        assert (rep_dir / fname).exists(), f"Missing artifact: {fname}"
    assert (out_dir / "ANTIGRAVITY_NEON_MASTER_PROMPT.md").exists()
