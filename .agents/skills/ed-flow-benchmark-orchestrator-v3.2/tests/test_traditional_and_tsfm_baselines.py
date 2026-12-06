"""
tests/test_traditional_and_tsfm_baselines.py
--------------------------------------------
Unit & mathematical invariant tests for `scripts/02b_traditional_and_tsfm_baselines.py`:
  - Exact RCP 2017 NEWS2 physiological scoring boundaries (Scale 1)
  - Erlang-C instability at rho >= 1 vs. Erlang-A guaranteed stability & P(Ab) = theta * E[W]
  - Erlang-R 2-node Fluid ODE positivity and QED square-root staffing
  - Operational Track B heuristics (Q-Lasso MSE reduction vs. Rolling Average 3h)
  - Log-Gamma GLM, Spline GAM, Fine-Gray IPCW CIF bounds, VAR & TSFM non-crossing [p10, p50, p90]
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def trad_mod() -> ModuleType:
    candidates = [
        REPO_ROOT / "scripts" / "02b_traditional_and_tsfm_baselines.py",
        REPO_ROOT / "src" / "ed_bench" / "02b_traditional_and_tsfm_baselines.py",
    ]
    for p in candidates:
        if p.exists():
            spec = importlib.util.spec_from_file_location("trad_02b", p)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["trad_02b"] = mod
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("02b_traditional_and_tsfm_baselines.py not found")


def test_news2_rcp2017_exact_physiological_boundaries(trad_mod: ModuleType) -> None:
    df = pd.DataFrame([
        # All normal: RR=16(0), SpO2=98(0), SBP=120(0), HR=75(0), Temp=98.6F/37.0C(0) -> 0, red=0
        {"resprate": 16, "o2sat": 98, "sbp": 120, "heartrate": 75, "temperature_f": 98.6},
        # Single red flag (SBP=85 -> 3), rest normal -> 3, red=1
        {"resprate": 18, "o2sat": 97, "sbp": 85, "heartrate": 80, "temperature_f": 98.6},
        # High severity: RR=26(3), SpO2=90(3), SBP=95(2), HR=135(3), Temp=102.9F/39.4C(2) -> 13, red=1
        {"resprate": 26, "o2sat": 90, "sbp": 95, "heartrate": 135, "temperature_f": 102.9},
        # Mild abnormalities: RR=22(2), SpO2=94(1), SBP=105(1), HR=98(1), Temp=96.0F/35.55C(1) -> 6, red=0
        {"resprate": 22, "o2sat": 94, "sbp": 105, "heartrate": 98, "temperature_f": 96.0},
    ])
    scores, red = trad_mod.compute_news2_scores(df)
    np.testing.assert_allclose(scores, [0.0, 3.0, 13.0, 6.0], atol=1e-9)
    np.testing.assert_allclose(red, [0.0, 1.0, 1.0, 0.0], atol=1e-9)


def test_erlang_c_a_and_r_mathematical_invariants(trad_mod: ModuleType) -> None:
    # Erlang-C: stable when rho < 1, unstable (inf wait) when rho >= 1
    ec_ok = trad_mod.solve_erlang_c(lam=0.20, mu=0.01, c=25)
    assert ec_ok["stable"] is True and 0.0 < ec_ok["p_wait"] < 1.0 and ec_ok["w_total_min"] > 100.0
    ec_ov = trad_mod.solve_erlang_c(lam=0.35, mu=0.01, c=25)
    assert ec_ov["stable"] is False and ec_ov["p_wait"] == 1.0

    # Erlang-A: remains finite & stable even at rho = 1.40, obeying P(Ab) = theta * E[W]
    theta = 0.004
    ea_ov = trad_mod.solve_erlang_a(lam=0.35, mu=0.01, theta=theta, c=25)
    assert ea_ov["offered_rho"] == pytest.approx(1.4, abs=1e-3)
    assert 0.0 < ea_ov["p_abandon_lwbs"] < 1.0
    assert ea_ov["p_abandon_lwbs"] == pytest.approx(theta * ea_ov["asa_wait_min"], abs=1e-3)
    assert ea_ov["expected_system_time_all_arrivals_min"] == pytest.approx(
        ea_ov["asa_wait_min"] + (1.0 - ea_ov["p_abandon_lwbs"]) / 0.01, abs=0.2
    )

    # Erlang-R: diurnal offered load R1(t) positive and QED staffing >= ceil(R1)
    er = trad_mod.solve_erlang_r_diurnal_mol(base_arrivals_per_hour=12.0, mu_per_hour=1.0, delta_per_hour=0.8, p_reenter=0.35, qos_beta=1.0)
    assert len(er["hourly_R1"]) == 24 and len(er["hourly_qed_staffing"]) == 24
    assert er["peak_offered_load_R1"] > er["trough_offered_load_R1"] > 0.0
    assert all(s >= r for s, r in zip(er["hourly_qed_staffing"], er["hourly_R1"]))


def test_operational_heuristics_qlasso_beats_rolling_average_and_tsfm_noncrossing(trad_mod: ModuleType) -> None:
    visits, hourly = trad_mod.simulate_track_b_queue_events(n_hours=360, n_beds=24, seed=42)
    ops = trad_mod.evaluate_operational_wait_heuristics(visits, n_beds=24)
    assert ops["q_lasso_mse_reduction_vs_ra_pct"] > 20.0

    var_tsfm, intervals = trad_mod.fit_var_and_tsfm_hourly_suite(hourly, seed=42)
    assert var_tsfm["var_multivariate"]["selected_lag_order_aic"] >= 1
    assert np.all(intervals["timesfm3_p10"] <= intervals["timesfm3_p50"] + 1e-9)
    assert np.all(intervals["timesfm3_p50"] <= intervals["timesfm3_p90"] + 1e-9)
    assert np.all(intervals["chronos2_p10"] <= intervals["chronos2_p50"] + 1e-9)
    assert np.all(intervals["chronos2_p50"] <= intervals["chronos2_p90"] + 1e-9)


def test_biostat_glm_gam_and_fine_gray_bounds(trad_mod: ModuleType) -> None:
    df = trad_mod.make_synthetic_ed_cohort(n_stays=600, seed=7)
    feats = trad_mod.NUMERIC_FEATURES + trad_mod.CATEGORICAL_FEATURES
    arts = trad_mod.fit_classical_clinical_and_biostat_baselines(df, feats)
    names = {a.name for a in arts}
    assert {"NEWS2_RCP2017_Bedside", "ESI_5Level_TriageOnly", "Log_Gamma_GLM", "Spline_Gamma_GAM", "FineGray_CompetingRisks"} == names
    for a in arts:
        assert np.all((a.prob_exceeds_4hr_test >= 0.0) & (a.prob_exceeds_4hr_test <= 1.0))
        assert np.all(a.pred_los_test > 0.0)
