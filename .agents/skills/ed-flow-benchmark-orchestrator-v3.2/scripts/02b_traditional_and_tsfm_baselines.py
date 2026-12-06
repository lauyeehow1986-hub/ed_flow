"""
02b_traditional_and_tsfm_baselines.py
-------------------------------------
Complete Traditional OR/Biostatistics + 2026 Time-Series Foundation Model (TSFM)
Baselines for `ed-flow-benchmark-orchestrator-v3`.

Spans 1917 Erlang queueing through late-2026 foundation forecasters so every
System-1 / ML / Hybrid model is rigorously benchmarked against operational,
analytical, clinical, econometric, and zero-shot TSFM standards:

  A. Real-Time Operational Wait-Time & Delay-Announcement Heuristics (Track B):
       1. Rolling Average (RA, 3h trailing service-entry window)
       2. 95th Percentile of Recent Waits (95P, 3h — Hong Kong HA dashboard)
       3. Exponential Smoothing (ES, alpha=0.3)
       4. Last-to-Enter-Service (LES) & Head-of-Line (HOL)
       5. Queue-Length Fluid Estimator (QLs = (Q + 1) / (c * mu))
       6. Q-Lasso (Ang et al., MSOM 2016: fluid queue ratios + L1 LassoCV)
  B. Analytical Queueing Theory (Track B):
       7. Erlang-C (M/M/c) delay probability & expected response time
       8. Erlang-A (M/M/c+M) exact birth-death recursion with LWBS abandonment
       9. Erlang-R (Yom-Tov & Mandelbaum) 2-node re-entrant Fluid ODE + QED staffing
  C. Classical Clinical Scores, Biostatistics & Econometrics (Track A & B):
      10. NEWS2 (Royal College of Physicians 2017 Scale 1 physiological matrix)
      11. ESI-Only 5-level Triage Baseline
      12. Log-Gamma GLM (`statsmodels` GLM Gamma + Log link)
      13. Spline GAM (`pygam` GammaGAM/LinearGAM or `sklearn` SplineTransformer + Gamma GLM)
      14. Fine-Gray Subdistribution Competing Risks (IPCW extended risk set)
      15. VAR (`statsmodels` Vector Autoregression on hourly multivariate census)
  D. Zero-Shot Time-Series Foundation Models (Track B):
      16. TimesFM 3.0 / 2.5 (`timesfm3` / `timesfm` multivariate + covariates + q10..q90)
      17. Chronos-2 (`amazon/chronos-2` `Chronos2Pipeline.predict_df` + q10/q50/q90)

Outputs match `03_models_benchmark.py` and `04_evaluate_tripod_ai.py` schemas
(`val_predictions_trad.parquet`, `test_predictions_trad.parquet`,
`tsfm_intervals.parquet`, `traditional_baselines_summary.json`).

Usage:
  uv run python scripts/02b_traditional_and_tsfm_baselines.py \
      --output-dir artifacts/traditional_and_tsfm \
      --seed 42
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

if sys.platform == "win32":
    sys.modules.setdefault("cvxopt", None)  # type: ignore[assignment]

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from statsmodels.tsa.api import VAR

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.traditional_tsfm")

FORBIDDEN_LEAKAGE_COLS = {
    "diagnosis",
    "icd_code",
    "icd_title",
    "icd_version",
    "outtime",
    "los_minutes",
    "exceeds_4hr",
    "requires_ed_med",
    "time_to_first_med_min",
    "disposition",
    "competing_risk_dispo",
    "hadm_id",
}

NUMERIC_FEATURES = [
    "acuity",
    "temperature_f",
    "heartrate",
    "resprate",
    "o2sat",
    "sbp",
    "dbp",
    "pain_numeric",
    "arrival_hour",
    "arrival_dow",
    "arrival_month",
    "diurnal_volume",
    "diurnal_median_los",
]
CATEGORICAL_FEATURES = ["gender", "arrival_transport"]
COMPETING_CLASSES = ["HOME", "ADMITTED", "RENEGED", "TRANSFER_EXPIRED"]


@dataclass
class BaselineArtifact:
    name: str
    family: str
    implementation_mode: Literal["native", "fallback"]
    prob_exceeds_4hr_val: np.ndarray
    prob_exceeds_4hr_test: np.ndarray
    pred_los_val: np.ndarray
    pred_los_test: np.ndarray
    latency_ms_per_patient: float = 0.0
    extra_metadata: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# 1. Exact Priority-Queue Event Simulator (Zero-Dependency Fallback for Track B)
# ---------------------------------------------------------------------------
def simulate_track_b_queue_events(
    n_hours: int = 720,
    n_beds: int = 28,
    base_arrivals_per_hour: float = 11.5,
    surge_multiplier: float = 1.85,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exact discrete-event multiclass priority M_t/G/c+G ED queue simulator with
    explicit service-entry timestamps and head-of-line tracking (works with or
    without `simpy`), producing realistic RA, 95P, ES, LES, HOL, QLs, Q-Lasso,
    Erlang-A/R, VAR, and TSFM series.
    """
    rng = np.random.default_rng(seed)

    # Generate non-homogeneous Poisson arrival timeline
    arrivals: list[tuple[float, int, int]] = []
    t = 0.0
    pid = 0
    horizon_min = float(n_hours * 60)
    while t < horizon_min:
        hod = (t / 60.0) % 24.0
        diurnal = 1.0 + 0.45 * math.sin(2.0 * math.pi * (hod - 9.0) / 24.0)
        is_surge = (int(t // 60) % 72) in (13, 14, 15, 16, 17)
        lam_per_min = (base_arrivals_per_hour * diurnal * (surge_multiplier if is_surge else 1.0)) / 60.0
        t += float(rng.exponential(1.0 / max(lam_per_min, 1e-4)))
        if t >= horizon_min:
            break
        acuity = int(rng.choice([1, 2, 3, 4, 5], p=[0.04, 0.24, 0.48, 0.20, 0.04]))
        pid += 1
        arrivals.append((t, pid, acuity))

    # Event-driven priority queue:
    # active_beds: min-heap of bed departure times
    # waiting_q: min-heap of (priority=acuity, arrival_min, pid, patience_deadline, service_min)
    active_beds: list[float] = []
    waiting_q: list[tuple[int, float, int, float, float]] = []
    # Track completed service entries as (service_start_min, wait_min, acuity)
    entered_service: list[tuple[float, float, int]] = []
    logs: list[dict[str, Any]] = []

    def _pop_valid_waiting(now: float) -> tuple[int, float, int, float, float] | None:
        while waiting_q:
            item = heapq.heappop(waiting_q)
            ac, arr_t, p_id, deadline, svc = item
            if deadline < now:
                wait_m = deadline - arr_t
                logs.append({
                    "pid": p_id, "acuity": ac, "hour_idx": int(arr_t // 60),
                    "arrival_min": arr_t, "service_start_min": np.nan, "departure_min": deadline,
                    "wait_min": wait_m, "service_min": 0.0, "los_min": wait_m,
                    "exceeds_4hr": int(wait_m > 240.0), "disposition": "RENEGED",
                    "queue_len_t0": np.nan, "queue_ahead_t0": np.nan,
                    "beds_occupied_t0": n_beds, "hol_wait_t0": np.nan,
                })
                continue
            return item
        return None

    def _advance_to(target_t: float) -> None:
        while active_beds and active_beds[0] <= target_t:
            dep_t = heapq.heappop(active_beds)
            nxt = _pop_valid_waiting(dep_t)
            if nxt is not None:
                ac, arr_t, p_id, _, svc = nxt
                w_min = dep_t - arr_t
                entered_service.append((dep_t, w_min, ac))
                heapq.heappush(active_beds, dep_t + svc)
                # Update placeholder record stored at arrival
                record_by_pid[p_id]["service_start_min"] = dep_t
                record_by_pid[p_id]["departure_min"] = dep_t + svc
                record_by_pid[p_id]["wait_min"] = w_min
                record_by_pid[p_id]["service_min"] = svc
                record_by_pid[p_id]["los_min"] = w_min + svc
                record_by_pid[p_id]["exceeds_4hr"] = int((w_min + svc) > 240.0)
                p_admit = {1: 0.78, 2: 0.56, 3: 0.34, 4: 0.08, 5: 0.02}[ac]
                record_by_pid[p_id]["disposition"] = "ADMITTED" if rng.random() < p_admit else "HOME"

    record_by_pid: dict[int, dict[str, Any]] = {}
    es_state = 15.0
    es_alpha = 0.30
    last_entered_idx = 0

    for arr_t, p_id, ac in arrivals:
        _advance_to(arr_t)

        # Advance ES state across all service entries since previous arrival
        while last_entered_idx < len(entered_service):
            _, w_e, _ = entered_service[last_entered_idx]
            es_state = es_alpha * w_e + (1.0 - es_alpha) * es_state
            last_entered_idx += 1

        # Prune expired reneges from waiting_q before measuring live snapshot
        still_waiting = []
        for item in waiting_q:
            if item[3] < arr_t:
                w_m = item[3] - item[1]
                record_by_pid[item[2]]["departure_min"] = item[3]
                record_by_pid[item[2]]["wait_min"] = w_m
                record_by_pid[item[2]]["service_min"] = 0.0
                record_by_pid[item[2]]["los_min"] = w_m
                record_by_pid[item[2]]["exceeds_4hr"] = int(w_m > 240.0)
                record_by_pid[item[2]]["disposition"] = "RENEGED"
            else:
                still_waiting.append(item)
        waiting_q = still_waiting
        heapq.heapify(waiting_q)

        q_len = len(waiting_q)
        q_ahead = sum(1 for item in waiting_q if item[0] <= ac)
        hol_wait = max((arr_t - item[1] for item in waiting_q), default=0.0)

        # Trailing 3-hour (180 min) service-entry waits for RA & 95P, plus LES
        recent_3h = [w for (st, w, _) in entered_service[-250:] if (arr_t - 180.0) <= st <= arr_t]
        ra_3h = float(np.mean(recent_3h)) if recent_3h else 10.0
        p95_3h = float(np.percentile(recent_3h, 95)) if recent_3h else 25.0
        les_wait = float(entered_service[-1][1]) if entered_service else 10.0
        same_ac_les = [w for (_, w, a) in entered_service[-120:] if a == ac]
        les_class = float(same_ac_les[-1]) if same_ac_les else les_wait

        mu_ln = {1: 5.2, 2: 4.95, 3: 4.65, 4: 4.05, 5: 3.65}[ac]
        svc_min = float(np.clip(rng.lognormal(mean=mu_ln, sigma=0.45), 18.0, 720.0))
        patience_min = float(rng.lognormal(mean=4.4, sigma=0.55)) if ac >= 4 else 1e6

        rec: dict[str, Any] = {
            "pid": p_id, "acuity": ac, "hour_idx": int(arr_t // 60),
            "hour_of_day": int((arr_t // 60) % 24), "day_of_week": int((arr_t // 1440) % 7),
            "arrival_min": arr_t, "service_start_min": np.nan, "departure_min": np.nan,
            "wait_min": np.nan, "service_min": svc_min, "los_min": np.nan,
            "exceeds_4hr": 0, "disposition": "CENSORED",
            "queue_len_t0": q_len, "queue_ahead_t0": q_ahead,
            "beds_occupied_t0": len(active_beds), "hol_wait_t0": hol_wait,
            "ra_3h_pred": ra_3h, "p95_3h_pred": p95_3h, "es_03_pred": es_state,
            "les_pred": les_wait, "les_class_pred": les_class,
        }
        record_by_pid[p_id] = rec

        if len(active_beds) < n_beds:
            entered_service.append((arr_t, 0.0, ac))
            heapq.heappush(active_beds, arr_t + svc_min)
            rec["service_start_min"] = arr_t
            rec["departure_min"] = arr_t + svc_min
            rec["wait_min"] = 0.0
            rec["los_min"] = svc_min
            rec["exceeds_4hr"] = int(svc_min > 240.0)
            p_admit = {1: 0.78, 2: 0.56, 3: 0.34, 4: 0.08, 5: 0.02}[ac]
            rec["disposition"] = "ADMITTED" if rng.random() < p_admit else "HOME"
        else:
            heapq.heappush(waiting_q, (ac, arr_t, p_id, arr_t + patience_min, svc_min))

    # Flush remaining events after horizon
    _advance_to(horizon_min + 2000.0)
    visits = pd.DataFrame(record_by_pid.values())
    visits = visits[visits["wait_min"].notna()].sort_values("arrival_min").reset_index(drop=True)

    hourly = (
        visits.groupby("hour_idx", as_index=False)
        .agg(
            arrivals=("pid", "count"),
            mean_queue_len=("queue_len_t0", "mean"),
            mean_wait_min=("wait_min", "mean"),
            mean_los_min=("los_min", "mean"),
            mean_service_min=("service_min", "mean"),
            lwbs_rate=("disposition", lambda s: float(np.mean(s == "RENEGED"))),
        )
        .sort_values("hour_idx")
        .reset_index(drop=True)
    )
    hourly["hour_of_day"] = hourly["hour_idx"] % 24
    hourly["day_of_week"] = (hourly["hour_idx"] // 24) % 7
    hourly["congestion_decile"] = pd.qcut(hourly["mean_queue_len"].rank(method="first"), q=10, labels=False) + 1
    return visits, hourly


# ---------------------------------------------------------------------------
# 2. Operational Wait-Time Heuristics: RA, 95P, ES, LES, HOL, QLs, Q-Lasso
# ---------------------------------------------------------------------------
def evaluate_operational_wait_heuristics(
    visits_df: pd.DataFrame, n_beds: int = 28
) -> dict[str, Any]:
    """
    Chronological 70% train / 30% test benchmark of real-world hospital wait-time
    dashboard predictors (RA 3h, 95P 3h, ES alpha=0.3, LES, HOL, QLs, and Q-Lasso).
    """
    df = visits_df.sort_values("arrival_min").reset_index(drop=True).copy()
    cut = int(len(df) * 0.70)
    tr, te = df.iloc[:cut].copy(), df.iloc[cut:].copy()

    # Estimate mean service rate mu_hat (patients per min per bed) strictly on TRAIN
    served_tr = tr[tr["disposition"] != "RENEGED"]
    mean_svc_min = float(served_tr["service_min"].mean())
    mu_hat = 1.0 / max(mean_svc_min, 1.0)

    # Fluid queue-length estimator QLs = (Q + 1) / (c * mu) when all beds busy else 0
    for frame in (tr, te):
        all_busy = (frame["beds_occupied_t0"] >= n_beds).astype(float)
        frame["qls_pred"] = all_busy * (frame["queue_len_t0"] + 1.0) / (n_beds * mu_hat)
        frame["qls_priority_pred"] = all_busy * (frame["queue_ahead_t0"] + 1.0) / (n_beds * mu_hat)
        frame["sin_hod"] = np.sin(2.0 * np.pi * frame["hour_of_day"] / 24.0)
        frame["cos_hod"] = np.cos(2.0 * np.pi * frame["hour_of_day"] / 24.0)

    # Q-Lasso (Ang et al., MSOM 2016): Fluid estimators + queue lengths + delay history + diurnal + acuity
    qlasso_feats = [
        "qls_pred", "qls_priority_pred", "queue_len_t0", "queue_ahead_t0",
        "beds_occupied_t0", "hol_wait_t0", "les_pred", "les_class_pred",
        "ra_3h_pred", "es_03_pred", "acuity", "sin_hod", "cos_hod",
    ]
    qlasso = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lasso", LassoCV(cv=5, random_state=42, max_iter=3000)),
    ])
    qlasso.fit(tr[qlasso_feats], tr["wait_min"].to_numpy(dtype=float))
    te["q_lasso_pred"] = np.clip(qlasso.predict(te[qlasso_feats]), 0.0, None)

    y_true = te["wait_min"].to_numpy(dtype=float)
    surge_q90 = float(np.quantile(tr["queue_len_t0"], 0.90))
    surge_mask = (te["queue_len_t0"] >= surge_q90).to_numpy()

    predictors = {
        "Rolling_Average_3h (RA)": te["ra_3h_pred"].to_numpy(),
        "Percentile_95_3h (95P_HK)": te["p95_3h_pred"].to_numpy(),
        "Exponential_Smoothing_0.3 (ES)": te["es_03_pred"].to_numpy(),
        "Last_to_Enter_Service (LES)": te["les_pred"].to_numpy(),
        "Head_of_Line (HOL)": te["hol_wait_t0"].to_numpy(),
        "Queue_Length_Fluid (QLs)": te["qls_pred"].to_numpy(),
        "Q_Lasso (Ang_MSOM_2016)": te["q_lasso_pred"].to_numpy(),
    }

    rows = []
    for name, pred in predictors.items():
        mse = float(np.mean((y_true - pred) ** 2))
        rows.append({
            "model": name,
            "mae_wait_min": round(float(mean_absolute_error(y_true, pred)), 2),
            "rmse_wait_min": round(float(root_mean_squared_error(y_true, pred)), 2),
            "mse_wait_min2": round(mse, 2),
            "mae_surge_wait_min": round(float(mean_absolute_error(y_true[surge_mask], pred[surge_mask])), 2) if surge_mask.any() else np.nan,
            "bias_min": round(float(np.mean(pred - y_true)), 2),
        })

    res_df = pd.DataFrame(rows).sort_values("mse_wait_min2")
    ra_mse = float(res_df.loc[res_df["model"] == "Rolling_Average_3h (RA)", "mse_wait_min2"].iloc[0])
    ql_mse = float(res_df.loc[res_df["model"] == "Q_Lasso (Ang_MSOM_2016)", "mse_wait_min2"].iloc[0])
    return {
        "n_test_visits": len(te),
        "estimated_mean_service_min": round(mean_svc_min, 2),
        "q_lasso_mse_reduction_vs_ra_pct": round(100.0 * (1.0 - ql_mse / max(ra_mse, 1e-6)), 2),
        "q_lasso_alpha": round(float(qlasso.named_steps["lasso"].alpha_), 5),
        "metrics_table": res_df.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 3. Analytical Queueing Theory: Erlang-C, Erlang-A & Erlang-R (MOL Fluid ODE)
# ---------------------------------------------------------------------------
def solve_erlang_c(lam: float, mu: float, c: int) -> dict[str, float]:
    """Exact M/M/c Erlang-C delay probability, queue wait W_q, and response time W."""
    a = lam / max(mu, 1e-9)
    rho = a / max(c, 1)
    if rho >= 1.0:
        return {"rho": round(rho, 4), "stable": False, "p_wait": 1.0, "wq_min": float("inf"), "w_total_min": float("inf")}
    # Log-safe recursion for a^k / k!
    terms = [1.0]
    for k in range(1, c):
        terms.append(terms[-1] * a / k)
    c_term = (terms[-1] * a / c) / (1.0 - rho)
    p_wait = c_term / (sum(terms) + c_term)
    wq = p_wait / (c * mu - lam)
    return {
        "rho": round(rho, 4),
        "stable": True,
        "p_wait": round(float(p_wait), 4),
        "wq_min": round(float(wq), 2),
        "w_total_min": round(float(wq + 1.0 / mu), 2),
    }


def solve_erlang_a(lam: float, mu: float, theta: float, c: int, max_extra_states: int = 800) -> dict[str, float]:
    """
    Exact M/M/c+M Erlang-A birth-death stationary metrics with abandonment rate theta.
    Always stable for any offered load lam/(c*mu) because abandonment drains the queue.
    """
    maxn = c + max_extra_states
    ratios = np.zeros(maxn + 1, dtype=float)
    ratios[0] = 1.0
    for n in range(1, maxn + 1):
        d_n = (n * mu) if n <= c else (c * mu + (n - c) * theta)
        ratios[n] = ratios[n - 1] * (lam / max(d_n, 1e-12))
        if n > c + 20 and ratios[n] < 1e-15 * np.max(ratios[: n + 1]):
            ratios = ratios[: n + 1]
            break
    probs = ratios / np.sum(ratios)
    idx = np.arange(len(probs))
    p_wait = float(probs[idx >= c].sum())
    lq = float(np.sum(np.maximum(idx - c, 0) * probs))
    asa_min = lq / max(lam, 1e-12)
    p_abandon = float(min(1.0, theta * asa_min))  # Garnett-Mandelbaum-Reiman identity P(Ab) = theta * E[W]
    # Note: asa_min is unconditional E[W] across all arrivals; Little's Law expected total system time for all arrivals is E[W] + (1 - P(Ab))/mu.
    return {
        "offered_rho": round(lam / max(c * mu, 1e-9), 4),
        "p_wait": round(p_wait, 4),
        "p_abandon_lwbs": round(p_abandon, 4),
        "lq_mean_queue": round(lq, 3),
        "asa_wait_min": round(asa_min, 2),
        "expected_system_time_all_arrivals_min": round(asa_min + (1.0 - p_abandon) / mu, 2),
        "expected_total_los_served_min": round(asa_min + 1.0 / mu, 2),
        "unconditional_wait_plus_service_min": round(asa_min + 1.0 / mu, 2),
    }


def solve_erlang_r_diurnal_mol(
    base_arrivals_per_hour: float = 11.5,
    mu_per_hour: float = 1.0,
    delta_per_hour: float = 0.8,
    p_reenter: float = 0.35,
    qos_beta: float = 1.0,
    surge_multiplier: float = 1.0,
) -> dict[str, Any]:
    """
    Yom-Tov & Mandelbaum Erlang-R Infinite-Server Modified Offered Load (MOL) Fluid ODE
    for QED staffing s(t) = ceil(R1(t) + beta*sqrt(R1(t))) (unconstrained server pool):
      dR1/dt = lambda(t) + delta * R2(t) - mu * R1(t)
      dR2/dt = p * mu * R1(t) - delta * R2(t)
    Integrates over 72h to reach periodic steady state and returns the final 24h profile.
    """
    def lam_fn(t_hr: float) -> float:
        diurnal = 1.0 + 0.45 * math.sin(2.0 * math.pi * ((t_hr % 24.0) - 9.0) / 24.0)
        return base_arrivals_per_hour * diurnal * surge_multiplier

    def ode(t_hr: float, y: np.ndarray) -> list[float]:
        r1, r2 = y
        dr1 = lam_fn(t_hr) + delta_per_hour * r2 - mu_per_hour * r1
        dr2 = p_reenter * mu_per_hour * r1 - delta_per_hour * r2
        return [dr1, dr2]

    t_eval = np.linspace(0.0, 72.0, 73)
    sol = solve_ivp(ode, (0.0, 72.0), y0=[10.0, 5.0], t_eval=t_eval, method="RK45")
    r1_24 = sol.y[0, -24:]
    r2_24 = sol.y[1, -24:]
    staff_24 = [int(math.ceil(r + qos_beta * math.sqrt(max(r, 0.0)))) for r in r1_24]
    return {
        "p_reenter": p_reenter,
        "mu_per_hour": mu_per_hour,
        "delta_per_hour": delta_per_hour,
        "qos_beta": qos_beta,
        "peak_offered_load_R1": round(float(np.max(r1_24)), 2),
        "trough_offered_load_R1": round(float(np.min(r1_24)), 2),
        "mean_content_lab_load_R2": round(float(np.mean(r2_24)), 2),
        "peak_qed_staffing_s": int(max(staff_24)),
        "trough_qed_staffing_s": int(min(staff_24)),
        "hourly_R1": [round(float(x), 2) for x in r1_24],
        "hourly_qed_staffing": staff_24,
    }


def fit_analytical_queueing_suite(visits_df: pd.DataFrame, n_beds: int = 28) -> dict[str, Any]:
    cut = int(len(visits_df) * 0.70)
    tr = visits_df.iloc[:cut]
    dur_min = max(float(tr["arrival_min"].max() - tr["arrival_min"].min()), 1.0)
    lam_min = len(tr) / dur_min
    served = tr[tr["disposition"] != "RENEGED"]
    mu_min = 1.0 / max(float(served["service_min"].mean()), 1.0)
    p_ab_emp = float(np.mean(tr["disposition"] == "RENEGED"))
    mean_w_emp = max(float(tr["wait_min"].mean()), 0.5)
    # Estimate patience rate theta from Garnett-Mandelbaum-Reiman identity P(Ab) = theta * E[W]
    theta_hat = max(p_ab_emp / mean_w_emp, 1e-4)

    return {
        "empirical_train_rates": {
            "lambda_per_hour": round(lam_min * 60.0, 3),
            "mu_per_hour_per_bed": round(mu_min * 60.0, 3),
            "estimated_patience_min": round(1.0 / theta_hat, 1),
            "empirical_lwbs_rate": round(p_ab_emp, 4),
            "empirical_mean_wait_min": round(mean_w_emp, 2),
        },
        "erlang_c_normal_load": solve_erlang_c(lam_min, mu_min, n_beds),
        "erlang_c_surge_1.6x": solve_erlang_c(lam_min * 1.6, mu_min, n_beds),
        "erlang_a_normal_load": solve_erlang_a(lam_min, mu_min, theta_hat, n_beds),
        "erlang_a_surge_1.6x": solve_erlang_a(lam_min * 1.6, mu_min, theta_hat, n_beds),
        "erlang_r_diurnal_mol": solve_erlang_r_diurnal_mol(
            base_arrivals_per_hour=lam_min * 60.0,
            mu_per_hour=mu_min * 60.0 * 1.8,  # physician consultation rate faster than total bed occupancy
            delta_per_hour=0.9,
            p_reenter=0.40,
            qos_beta=1.0,
        ),
    }


# ---------------------------------------------------------------------------
# 4. Classical Clinical Scores (NEWS2, ESI), Log-Gamma GLM, GAM & Fine-Gray
# ---------------------------------------------------------------------------
def compute_news2_scores(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Royal College of Physicians (2017) NEWS2 Scale 1 physiological scoring matrix
    applied to ED triage vitals (temperature_f converted to Celsius automatically).
    Returns (aggregate_news2_score, single_red_flag_indicator).
    """
    n = len(df)
    rr = df["resprate"].to_numpy(dtype=float)
    o2 = df["o2sat"].to_numpy(dtype=float)
    sbp = df["sbp"].to_numpy(dtype=float)
    hr = df["heartrate"].to_numpy(dtype=float)
    temp_f = df["temperature_f"].to_numpy(dtype=float)
    temp_c = (temp_f - 32.0) * (5.0 / 9.0)

    s_rr = np.zeros(n, dtype=float)
    s_rr[rr <= 8] = 3
    s_rr[(rr >= 9) & (rr <= 11)] = 1
    s_rr[(rr >= 21) & (rr <= 24)] = 2
    s_rr[rr >= 25] = 3

    s_o2 = np.zeros(n, dtype=float)
    s_o2[o2 <= 91] = 3
    s_o2[(o2 >= 92) & (o2 <= 93)] = 2
    s_o2[(o2 >= 94) & (o2 <= 95)] = 1

    s_sbp = np.zeros(n, dtype=float)
    s_sbp[sbp <= 90] = 3
    s_sbp[(sbp >= 91) & (sbp <= 100)] = 2
    s_sbp[(sbp >= 101) & (sbp <= 110)] = 1
    s_sbp[sbp >= 220] = 3

    s_hr = np.zeros(n, dtype=float)
    s_hr[hr <= 40] = 3
    s_hr[(hr >= 41) & (hr <= 50)] = 1
    s_hr[(hr >= 91) & (hr <= 110)] = 1
    s_hr[(hr >= 111) & (hr <= 130)] = 2
    s_hr[hr >= 131] = 3

    s_temp = np.zeros(n, dtype=float)
    s_temp[temp_c <= 35.0] = 3
    s_temp[(temp_c > 35.0) & (temp_c <= 36.0)] = 1
    s_temp[(temp_c > 38.0) & (temp_c <= 39.0)] = 1
    s_temp[temp_c > 39.0] = 2

    total = s_rr + s_o2 + s_sbp + s_hr + s_temp
    red_flag = ((s_rr == 3) | (s_o2 == 3) | (s_sbp == 3) | (s_hr == 3) | (s_temp == 3)).astype(float)
    return total, red_flag


def fit_fine_gray_subdistribution_ipcw(
    durations: np.ndarray,
    events: np.ndarray,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    cause_of_interest: int = 1,
    horizon_min: float = 240.0,
    l2_pen: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fine & Gray (1999) Proportional Subdistribution Hazards model via IPCW-weighted
    extended risk sets (Fine & Gray JASA 1999).
      events: 0 = censored, 1..K = competing causes.
    Returns (beta_hat, cif_val_at_horizon, cif_test_at_horizon).
    """
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    n, p = X_train.shape

    # Kaplan-Meier censoring survival G(t) (for uncensored administrative data G(t)=1)
    order = np.argsort(t)
    t_s, e_s, X_s = t[order], e[order], X_train[order]
    event_idx = np.where(e_s == cause_of_interest)[0]
    if len(event_idx) < 5:
        base_rate = float(np.mean((e == cause_of_interest) & (t <= horizon_min)))
        return np.zeros(p), np.full(len(X_val), base_rate), np.full(len(X_test), base_rate)

    # Censoring KM G(t)
    g_vals = np.ones(n, dtype=float)
    g_cur = 1.0
    for i in range(n):
        if e_s[i] == 0:
            at_risk = n - i
            g_cur *= max(1.0 - 1.0 / max(at_risk, 1), 1e-3)
        g_vals[i] = g_cur

    # Subsample event times if very large to keep partial likelihood fast on CPU
    if len(event_idx) > 400:
        event_idx = event_idx[np.linspace(0, len(event_idx) - 1, 400, dtype=int)]

    # Extended risk set weights: subjects with competing event (e != 0 and e != cause) stay in risk set
    is_competing = (e_s != 0) & (e_s != cause_of_interest)

    def neg_partial_ll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X_s @ beta, -15.0, 15.0)
        exp_eta = np.exp(eta)
        ll = 0.0
        grad = np.zeros(p, dtype=float)
        for i in event_idx:
            # At risk: all j >= i (still event-free) PLUS competing events j < i weighted by G(t_i)/G(t_j)
            w = np.zeros(n, dtype=float)
            w[i:] = 1.0
            comp_before = is_competing & (np.arange(n) < i)
            if comp_before.any():
                w[comp_before] = np.clip(g_vals[i] / np.clip(g_vals[comp_before], 1e-4, 1.0), 0.0, 1.0)
            w_exp = w * exp_eta
            denom = float(np.sum(w_exp))
            ll += eta[i] - math.log(max(denom, 1e-12))
            grad += X_s[i] - (w_exp @ X_s) / max(denom, 1e-12)
        nll = -ll / len(event_idx) + 0.5 * l2_pen * float(beta @ beta)
        ngrad = -grad / len(event_idx) + l2_pen * beta
        return nll, ngrad

    res = minimize(neg_partial_ll_and_grad, x0=np.zeros(p), jac=True, method="L-BFGS-B")
    beta = res.x

    # Breslow baseline subdistribution cumulative hazard H_{k0}(horizon)
    exp_eta = np.exp(np.clip(X_s @ beta, -15.0, 15.0))
    h0_horizon = 0.0
    all_cause_idx = np.where((e_s == cause_of_interest) & (t_s <= horizon_min))[0]
    for i in all_cause_idx:
        w = np.zeros(n, dtype=float)
        w[i:] = 1.0
        comp_before = is_competing & (np.arange(n) < i)
        if comp_before.any():
            w[comp_before] = np.clip(g_vals[i] / np.clip(g_vals[comp_before], 1e-4, 1.0), 0.0, 1.0)
        h0_horizon += 1.0 / max(float(np.sum(w * exp_eta)), 1e-12)

    cif_val = 1.0 - np.exp(-h0_horizon * np.exp(np.clip(X_val @ beta, -15.0, 15.0)))
    cif_test = 1.0 - np.exp(-h0_horizon * np.exp(np.clip(X_test @ beta, -15.0, 15.0)))
    return beta, np.clip(cif_val, 0.001, 0.999), np.clip(cif_test, 0.001, 0.999)


def fit_classical_clinical_and_biostat_baselines(
    df: pd.DataFrame, feature_cols: list[str]
) -> list[BaselineArtifact]:
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    artifacts: list[BaselineArtifact] = []

    # 1. NEWS2 Clinical Bedside Score
    t0 = time.perf_counter()
    n2_tr, rf_tr = compute_news2_scores(tr)
    n2_va, rf_va = compute_news2_scores(va)
    n2_te, rf_te = compute_news2_scores(te)
    X_n2_tr, X_n2_va, X_n2_te = np.column_stack([n2_tr, rf_tr]), np.column_stack([n2_va, rf_va]), np.column_stack([n2_te, rf_te])
    clf_n2 = LogisticRegression().fit(X_n2_tr, tr["exceeds_4hr"])
    reg_n2 = Ridge(alpha=1.0).fit(X_n2_tr, tr["los_minutes"])
    artifacts.append(BaselineArtifact(
        name="NEWS2_RCP2017_Bedside",
        family="ClinicalScore",
        implementation_mode="native",
        prob_exceeds_4hr_val=clf_n2.predict_proba(X_n2_va)[:, 1],
        prob_exceeds_4hr_test=clf_n2.predict_proba(X_n2_te)[:, 1],
        pred_los_val=np.clip(reg_n2.predict(X_n2_va), 15.0, 1440.0),
        pred_los_test=np.clip(reg_n2.predict(X_n2_te), 15.0, 1440.0),
        latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4),
        extra_metadata={
            "mean_news2_test": round(float(n2_te.mean()), 2),
            "pct_news2_ge_5": round(float(np.mean(n2_te >= 5)), 4),
            "news2_parameters_scored": 5,
            "news2_omitted_parameters": ["consciousness_acvpu", "supplemental_o2"],
        },
    ))

    # 2. ESI-Only 5-Level Triage Baseline
    t0 = time.perf_counter()
    esi_enc = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value=3)),
        ("ohe", OneHotEncoder(categories=[[1, 2, 3, 4, 5]], handle_unknown="ignore", sparse_output=False)),
    ])
    X_e_tr = esi_enc.fit_transform(tr[["acuity"]])
    X_e_va = esi_enc.transform(va[["acuity"]])
    X_e_te = esi_enc.transform(te[["acuity"]])
    clf_e = LogisticRegression().fit(X_e_tr, tr["exceeds_4hr"])
    reg_e = Ridge(alpha=1.0).fit(X_e_tr, tr["los_minutes"])
    artifacts.append(BaselineArtifact(
        name="ESI_5Level_TriageOnly",
        family="ClinicalScore",
        implementation_mode="native",
        prob_exceeds_4hr_val=clf_e.predict_proba(X_e_va)[:, 1],
        prob_exceeds_4hr_test=clf_e.predict_proba(X_e_te)[:, 1],
        pred_los_val=np.clip(reg_e.predict(X_e_va), 15.0, 1440.0),
        pred_los_test=np.clip(reg_e.predict(X_e_te), 15.0, 1440.0),
        latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4),
    ))

    # Shared standardized tabular design matrix
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_FEATURES]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="MISSING")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"))]), CATEGORICAL_FEATURES),
    ])
    X_tr, X_va, X_te = prep.fit_transform(tr[feature_cols]), prep.transform(va[feature_cols]), prep.transform(te[feature_cols])

    # 3. Log-Gamma GLM (statsmodels Gamma family + Log link)
    t0 = time.perf_counter()
    Xc_tr, Xc_va, Xc_te = sm.add_constant(X_tr, has_constant="add"), sm.add_constant(X_va, has_constant="add"), sm.add_constant(X_te, has_constant="add")
    glm_gamma = sm.GLM(
        np.clip(tr["los_minutes"].to_numpy(dtype=float), 1.0, None),
        Xc_tr,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit()
    los_tr_g = np.clip(glm_gamma.predict(Xc_tr), 10.0, 2400.0)
    los_va_g = np.clip(glm_gamma.predict(Xc_va), 10.0, 2400.0)
    los_te_g = np.clip(glm_gamma.predict(Xc_te), 10.0, 2400.0)
    clf_g = LogisticRegression().fit(np.log(los_tr_g).reshape(-1, 1), tr["exceeds_4hr"])
    artifacts.append(BaselineArtifact(
        name="Log_Gamma_GLM",
        family="ClassicalBiostat",
        implementation_mode="native",
        prob_exceeds_4hr_val=clf_g.predict_proba(np.log(los_va_g).reshape(-1, 1))[:, 1],
        prob_exceeds_4hr_test=clf_g.predict_proba(np.log(los_te_g).reshape(-1, 1))[:, 1],
        pred_los_val=los_va_g,
        pred_los_test=los_te_g,
        latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4),
        extra_metadata={"aic": round(float(glm_gamma.aic), 2), "scale_dispersion": round(float(glm_gamma.scale), 4)},
    ))

    # 4. Spline GAM (`pygam.GammaGAM` if installed, else B-Spline + Log-Gamma GLM)
    t0 = time.perf_counter()
    gam_mode: Literal["native", "fallback"] = "native"
    try:
        from pygam import GammaGAM

        gam = GammaGAM(max_iter=150).fit(X_tr, np.clip(tr["los_minutes"].to_numpy(dtype=float), 1.0, None))
        los_tr_gam = np.clip(gam.predict(X_tr), 10.0, 2400.0)
        los_va_gam = np.clip(gam.predict(X_va), 10.0, 2400.0)
        los_te_gam = np.clip(gam.predict(X_te), 10.0, 2400.0)
    except Exception:
        # Pure statsmodels + sklearn cubic B-spline additive model on numeric vitals & arrival hour
        gam_mode = "fallback"
        sp_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("spl", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
        ])
        S_tr = sm.add_constant(sp_pipe.fit_transform(tr[num_cols]), has_constant="add")
        S_va = sm.add_constant(sp_pipe.transform(va[num_cols]), has_constant="add")
        S_te = sm.add_constant(sp_pipe.transform(te[num_cols]), has_constant="add")
        gam_glm = sm.GLM(np.clip(tr["los_minutes"].to_numpy(dtype=float), 1.0, None), S_tr, family=sm.families.Gamma(link=sm.families.links.Log())).fit_regularized(alpha=0.01, L1_wt=0.0)
        los_tr_gam = np.clip(gam_glm.predict(S_tr), 10.0, 2400.0)
        los_va_gam = np.clip(gam_glm.predict(S_va), 10.0, 2400.0)
        los_te_gam = np.clip(gam_glm.predict(S_te), 10.0, 2400.0)

    clf_gam = LogisticRegression().fit(np.log(los_tr_gam).reshape(-1, 1), tr["exceeds_4hr"])
    artifacts.append(BaselineArtifact(
        name="Spline_Gamma_GAM",
        family="ClassicalBiostat",
        implementation_mode=gam_mode,
        prob_exceeds_4hr_val=clf_gam.predict_proba(np.log(los_va_gam).reshape(-1, 1))[:, 1],
        prob_exceeds_4hr_test=clf_gam.predict_proba(np.log(los_te_gam).reshape(-1, 1))[:, 1],
        pred_los_val=los_va_gam,
        pred_los_test=los_te_gam,
        latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4),
    ))

    # 5. Fine-Gray Competing-Risks Subdistribution Hazard (IPCW extended risk set)
    t0 = time.perf_counter()
    dispo_code = {"HOME": 1, "ADMITTED": 2, "RENEGED": 3, "TRANSFER_EXPIRED": 4}
    ev_tr = tr["competing_risk_dispo"].map(dispo_code).fillna(1).astype(int).to_numpy()
    dur_tr = np.clip(tr["los_minutes"].to_numpy(dtype=float), 1.0, 2880.0)

    # Fit cause-specific Fine-Gray CIF for HOME (1), ADMITTED (2), and RENEGED (3) at t = 240 min
    _, cif_home_va, cif_home_te = fit_fine_gray_subdistribution_ipcw(dur_tr, ev_tr, X_tr, X_va, X_te, cause_of_interest=1, horizon_min=240.0)
    beta_adm, cif_adm_va, cif_adm_te = fit_fine_gray_subdistribution_ipcw(dur_tr, ev_tr, X_tr, X_va, X_te, cause_of_interest=2, horizon_min=240.0)
    _, cif_ren_va, cif_ren_te = fit_fine_gray_subdistribution_ipcw(dur_tr, ev_tr, X_tr, X_va, X_te, cause_of_interest=3, horizon_min=240.0)

    # Probability still in ED at 240 min = 1 - sum_k F_k(240 | x)
    p4_va_fg = np.clip(1.0 - (cif_home_va + cif_adm_va + cif_ren_va), 0.01, 0.99)
    p4_te_fg = np.clip(1.0 - (cif_home_te + cif_adm_te + cif_ren_te), 0.01, 0.99)
    artifacts.append(BaselineArtifact(
        name="FineGray_CompetingRisks",
        family="ClassicalBiostat",
        implementation_mode="native",
        prob_exceeds_4hr_val=p4_va_fg,
        prob_exceeds_4hr_test=p4_te_fg,
        pred_los_val=los_va_g,
        pred_los_test=los_te_g,
        latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4),
        extra_metadata={
            "mean_cif_admitted_240m_test": round(float(cif_adm_te.mean()), 4),
            "mean_cif_home_240m_test": round(float(cif_home_te.mean()), 4),
            "mean_cif_reneged_240m_test": round(float(cif_ren_te.mean()), 4),
            "admitted_subdist_beta_l2": round(float(np.linalg.norm(beta_adm)), 4),
        },
    ))
    return artifacts


# ---------------------------------------------------------------------------
# 5. Multivariate VAR Econometrics & Zero-Shot TSFM Wrappers (TimesFM 3 / Chronos-2)
# ---------------------------------------------------------------------------
def fit_var_and_tsfm_hourly_suite(
    hourly_sim: pd.DataFrame, horizon_steps: int = 24, seed: int = 42
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Benchmarks multivariate Vector Autoregression (`statsmodels` VAR) alongside
    zero-shot Time-Series Foundation Models (`TimesFM 3.0 / 2.5` and `Chronos-2`)
    on rolling 24-hour Track B congestion windows, exporting [p10, p50, p90] intervals.
    """
    h_df = hourly_sim.sort_values("hour_idx").reset_index(drop=True).copy()
    cut = int(len(h_df) * 0.70)
    tr_h, te_h = h_df.iloc[:cut].copy(), h_df.iloc[cut:].copy()

    # --- A. Multivariate VAR on [arrivals, mean_queue_len, mean_wait_min, lwbs_rate] ---
    var_cols = ["arrivals", "mean_queue_len", "mean_wait_min", "lwbs_rate"]
    # Add tiny jitter to lwbs_rate if constant to guarantee full-rank covariance
    var_mat = h_df[var_cols].to_numpy(dtype=float).copy()
    if np.std(var_mat[:cut, 3]) < 1e-8:
        var_mat[:, 3] += np.random.default_rng(seed).normal(0, 1e-5, size=len(var_mat))
    var_model = VAR(var_mat[:cut])
    var_res = var_model.fit(maxlags=min(12, max(2, cut // 12)), ic="aic")
    k_ar = max(1, int(var_res.k_ar))

    var_preds = []
    for idx in range(cut, len(h_df)):
        hist = var_mat[idx - k_ar : idx]
        fc = var_res.forecast(hist, steps=1)[0]
        var_preds.append(max(0.0, float(fc[2])))  # index 2 = mean_wait_min
    var_preds_arr = np.array(var_preds, dtype=float)
    y_test_wait = te_h["mean_wait_min"].to_numpy(dtype=float)

    # --- B. Zero-Shot TimesFM 3.0 / 2.5 Wrapper ---
    tfm_mode: Literal["native", "fallback"] = "fallback"
    tfm_p50, tfm_p10, tfm_p90 = None, None, None
    try:
        from timesfm3 import ModelConfig, TimesFM3Evaluator

        cfg = ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch", per_core_batch_size=8, device="cpu")
        forecaster = TimesFM3Evaluator(cfg)
        target_ctx = tr_h[["mean_wait_min", "mean_queue_len"]].to_numpy(dtype=np.float32).T
        past_fut_cov = np.vstack([
            np.sin(2.0 * np.pi * h_df["hour_of_day"].to_numpy(dtype=np.float32) / 24.0),
            np.cos(2.0 * np.pi * h_df["hour_of_day"].to_numpy(dtype=np.float32) / 24.0),
        ])
        out_list = list(forecaster.predict_batch(
            contexts=[target_ctx],
            horizon=len(te_h),
            past_future_covariates=[past_fut_cov[:, : len(tr_h) + len(te_h)]],
            return_quantiles=True,
        ))
        tfm_p50 = np.clip(out_list[0].forecast[0], 0.0, None)
        tfm_p10 = np.clip(out_list[0].quantiles[0, :, 0], 0.0, tfm_p50)
        tfm_p90 = np.maximum(tfm_p50, out_list[0].quantiles[0, :, 8])
        tfm_mode = "native"
    except Exception:
        # Transparent seasonal quantile GBDT fallback when TimesFM 3.0 weights/torch are absent
        lag_df = h_df.copy()
        fcols = ["hour_of_day", "day_of_week"]
        for lag in (1, 2, 3, 6, 12, 24):
            lag_df[f"w_lag_{lag}"] = lag_df["mean_wait_min"].shift(lag).bfill()
            lag_df[f"q_lag_{lag}"] = lag_df["mean_queue_len"].shift(lag).bfill()
            fcols.extend([f"w_lag_{lag}", f"q_lag_{lag}"])
        X_tr_l, y_tr_l = lag_df.iloc[:cut][fcols], lag_df.iloc[:cut]["mean_wait_min"]
        X_te_l = lag_df.iloc[cut:][fcols]
        g10 = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=120, max_depth=3, random_state=seed).fit(X_tr_l, y_tr_l)
        g50 = GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=120, max_depth=3, random_state=seed).fit(X_tr_l, y_tr_l)
        g90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=120, max_depth=3, random_state=seed).fit(X_tr_l, y_tr_l)
        tfm_p50 = np.clip(g50.predict(X_te_l), 0.0, None)
        tfm_p10 = np.clip(np.minimum(g10.predict(X_te_l), tfm_p50), 0.0, None)
        tfm_p90 = np.maximum(g90.predict(X_te_l), tfm_p50)

    # --- C. Zero-Shot Chronos-2 Wrapper ---
    chr_mode: Literal["native", "fallback"] = "fallback"
    try:
        from chronos import Chronos2Pipeline
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache("amazon/chronos-2", "config.json")
        if cached_cfg is None:
            raise FileNotFoundError("amazon/chronos-2 not in local HF cache; using fast VAR conformal fallback")
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", local_files_only=True)
        ctx_df = pd.DataFrame({
            "id": "ED_MAIN",
            "timestamp": pd.date_range("2025-01-01", periods=len(tr_h), freq="h"),
            "target": tr_h["mean_wait_min"].to_numpy(dtype=float),
            "hour_of_day": tr_h["hour_of_day"].to_numpy(dtype=float),
        })
        fut_df = pd.DataFrame({
            "id": "ED_MAIN",
            "timestamp": pd.date_range("2025-01-01", periods=len(h_df), freq="h")[len(tr_h):],
            "hour_of_day": te_h["hour_of_day"].to_numpy(dtype=float),
        })
        pred_df = pipe.predict_df(ctx_df, future_df=fut_df, prediction_length=len(te_h), quantile_levels=[0.1, 0.5, 0.9])
        chr_p10 = np.clip(pred_df["0.1"].to_numpy(dtype=float), 0.0, None)
        chr_p50 = np.clip(pred_df["0.5"].to_numpy(dtype=float), 0.0, None)
        chr_p90 = np.maximum(chr_p50, pred_df["0.9"].to_numpy(dtype=float))
        chr_mode = "native"
    except Exception:
        # Transparent residual-conformal VAR quantile fallback when chronos-forecasting>=2.0 is absent
        res_std = float(np.std(var_res.resid[:, 2], ddof=1))
        chr_p50 = np.clip(var_preds_arr, 0.0, None)
        chr_p10 = np.clip(chr_p50 - 1.2816 * res_std, 0.0, None)
        chr_p90 = chr_p50 + 1.2816 * res_std

    tsfm_intervals = pd.DataFrame({
        "hour_idx": te_h["hour_idx"].to_numpy(),
        "congestion_decile": te_h["congestion_decile"].to_numpy(),
        "y_true_wait_min": y_test_wait,
        "var_pred_wait_min": var_preds_arr,
        "timesfm3_p10": tfm_p10,
        "timesfm3_p50": tfm_p50,
        "timesfm3_p90": tfm_p90,
        "chronos2_p10": chr_p10,
        "chronos2_p50": chr_p50,
        "chronos2_p90": chr_p90,
    })

    def _cov_width(lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
        return round(float(np.mean((y_test_wait >= lo) & (y_test_wait <= hi))), 4), round(float(np.mean(hi - lo)), 2)

    tfm_cov, tfm_w = _cov_width(tfm_p10, tfm_p90)
    chr_cov, chr_w = _cov_width(chr_p10, chr_p90)

    summary = {
        "n_test_hours": len(te_h),
        "var_multivariate": {
            "selected_lag_order_aic": k_ar,
            "mae_wait_min": round(float(mean_absolute_error(y_test_wait, var_preds_arr)), 2),
            "rmse_wait_min": round(float(root_mean_squared_error(y_test_wait, var_preds_arr)), 2),
        },
        "timesfm_3_0": {
            "implementation_mode": tfm_mode,
            "mae_wait_min": round(float(mean_absolute_error(y_test_wait, tfm_p50)), 2),
            "rmse_wait_min": round(float(root_mean_squared_error(y_test_wait, tfm_p50)), 2),
            "p10_p90_empirical_coverage": tfm_cov,
            "p10_p90_mean_width_min": tfm_w,
        },
        "chronos_2": {
            "implementation_mode": chr_mode,
            "mae_wait_min": round(float(mean_absolute_error(y_test_wait, chr_p50)), 2),
            "rmse_wait_min": round(float(root_mean_squared_error(y_test_wait, chr_p50)), 2),
            "p10_p90_empirical_coverage": chr_cov,
            "p10_p90_mean_width_min": chr_w,
        },
    }
    return summary, tsfm_intervals


# ---------------------------------------------------------------------------
# 6. Synthetic Cohort Builder & Main CLI Entrypoint
# ---------------------------------------------------------------------------
def make_synthetic_ed_cohort(n_stays: int = 1800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subjects = rng.integers(10_000_000, 10_000_000 + int(n_stays * 0.72), size=n_stays)
    acuity = rng.choice([1, 2, 3, 4, 5], size=n_stays, p=[0.04, 0.24, 0.48, 0.20, 0.04]).astype(float)
    transport = rng.choice(["WALK IN", "AMBULANCE", "UNKNOWN"], size=n_stays, p=[0.62, 0.34, 0.04])
    hod, dow, month = rng.integers(0, 24, size=n_stays), rng.integers(0, 7, size=n_stays), rng.integers(1, 13, size=n_stays)
    hr = rng.normal(86 + 10 * (3 - acuity), 16, size=n_stays)
    sbp = rng.normal(130 - 6 * (3 - acuity), 20, size=n_stays)
    o2 = np.clip(rng.normal(97.5 - 1.0 * (acuity == 1), 2.1, size=n_stays), 82, 100)
    rr = np.clip(rng.normal(18 + 2.5 * (acuity <= 2), 3.5, size=n_stays), 6, 36)
    temp_f = rng.normal(98.5 + 0.4 * (acuity <= 2), 1.1, size=n_stays)

    base_mu = 5.42 - 0.31 * (acuity - 1) + 0.20 * (transport == "AMBULANCE") + 0.008 * np.maximum(hr - 100, 0) + 0.10 * np.sin(2 * np.pi * (hod - 9) / 24)
    los = np.clip(rng.lognormal(mean=base_mu, sigma=0.45), 20.0, 1440.0)
    dispo = np.where(
        rng.random(n_stays) < 0.035,
        "RENEGED",
        np.where(rng.random(n_stays) < np.clip(0.75 - 0.16 * (acuity - 1), 0.05, 0.85), "ADMITTED", "HOME"),
    )
    df = pd.DataFrame({
        "subject_id": subjects,
        "stay_id": np.arange(30_000_000, 30_000_000 + n_stays),
        "los_minutes": los,
        "exceeds_4hr": (los > 240.0).astype(int),
        "competing_risk_dispo": dispo,
        "acuity": acuity,
        "temperature_f": temp_f,
        "heartrate": hr,
        "resprate": rr,
        "o2sat": o2,
        "sbp": sbp,
        "dbp": rng.normal(76, 13, size=n_stays),
        "pain_numeric": rng.integers(0, 11, size=n_stays).astype(float),
        "arrival_hour": hod,
        "arrival_dow": dow,
        "arrival_month": month,
        "gender": rng.choice(["F", "M"], size=n_stays),
        "arrival_transport": transport,
        "diurnal_volume": rng.integers(50, 220, size=n_stays),
        "diurnal_median_los": rng.normal(210, 25, size=n_stays),
    })
    uniq = pd.Series(df["subject_id"].unique()).sample(frac=1.0, random_state=seed).to_numpy()
    n_tr, n_va = int(len(uniq) * 0.70), int(len(uniq) * 0.15)
    df["split"] = df["subject_id"].map({s: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test")) for i, s in enumerate(uniq)})
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Traditional OR/Biostat & TSFM ED Baselines")
    parser.add_argument("--features-parquet", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="artifacts/traditional_and_tsfm")
    parser.add_argument("--n-beds", type=int, default=28)
    parser.add_argument("--n-sim-hours", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.features_parquet and Path(args.features_parquet).exists():
        fp = Path(args.features_parquet)
        df = pd.read_csv(fp) if fp.suffix.lower() == ".csv" else pd.read_parquet(fp)
    else:
        df = make_synthetic_ed_cohort(n_stays=1800, seed=args.seed)

    # 1. Track B queue replay -> Operational heuristics, Analytical Erlang-C/A/R, VAR & TSFMs
    visits_sim, hourly_sim = simulate_track_b_queue_events(n_hours=args.n_sim_hours, n_beds=args.n_beds, seed=args.seed)
    ops_heuristics = evaluate_operational_wait_heuristics(visits_sim, n_beds=args.n_beds)
    erlang_suite = fit_analytical_queueing_suite(visits_sim, n_beds=args.n_beds)
    var_tsfm_summary, tsfm_intervals = fit_var_and_tsfm_hourly_suite(hourly_sim, seed=args.seed)

    # 2. Track A classical clinical scores & biostatistics
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    leaked = set(feature_cols).intersection(FORBIDDEN_LEAKAGE_COLS)
    if leaked:
        raise ValueError(f"LEAKAGE DETECTED: {sorted(leaked)}")
    biostat_arts = fit_classical_clinical_and_biostat_baselines(df, feature_cols)

    # Export unified Parquet / CSV / JSON artifacts
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    val_pred = pd.DataFrame({"stay_id": val_df["stay_id"], "y_exceeds_4hr": val_df["exceeds_4hr"], "y_los_min": val_df["los_minutes"]})
    test_pred = pd.DataFrame({"stay_id": test_df["stay_id"], "y_exceeds_4hr": test_df["exceeds_4hr"], "y_los_min": test_df["los_minutes"]})

    biostat_summary = []
    yt = test_df["exceeds_4hr"].to_numpy()
    yl = test_df["los_minutes"].to_numpy(dtype=float)
    for a in biostat_arts:
        val_pred[f"prob4__{a.name}"] = a.prob_exceeds_4hr_val
        val_pred[f"los__{a.name}"] = a.pred_los_val
        test_pred[f"prob4__{a.name}"] = a.prob_exceeds_4hr_test
        test_pred[f"los__{a.name}"] = a.pred_los_test
        acc = float(accuracy_score(yt, (a.prob_exceeds_4hr_test >= 0.5).astype(int)))
        brier = float(brier_score_loss(yt, a.prob_exceeds_4hr_test))
        biostat_summary.append({
            "model": a.name,
            "family": a.family,
            "mode": a.implementation_mode,
            "auroc": round(float(roc_auc_score(yt, a.prob_exceeds_4hr_test)), 4),
            "pr_auc": round(float(average_precision_score(yt, a.prob_exceeds_4hr_test)), 4),
            "brier": round(brier, 4),
            "aa_decision_score": round(50.0 * (1.0 + acc - brier), 2),
            "mae_los_min": round(float(mean_absolute_error(yl, a.pred_los_test)), 2),
            "rmse_los_min": round(float(root_mean_squared_error(yl, a.pred_los_test)), 2),
        })

    # Write CSVs (always available) and Parquet (if pyarrow/fastparquet installed)
    val_pred.to_csv(out_dir / "val_predictions_trad.csv", index=False)
    test_pred.to_csv(out_dir / "test_predictions_trad.csv", index=False)
    tsfm_intervals.to_csv(out_dir / "tsfm_intervals.csv", index=False)
    try:
        val_pred.to_parquet(out_dir / "val_predictions_trad.parquet", index=False)
        test_pred.to_parquet(out_dir / "test_predictions_trad.parquet", index=False)
        tsfm_intervals.to_parquet(out_dir / "tsfm_intervals.parquet", index=False)
    except Exception:
        pass

    full_summary = {
        "operational_wait_heuristics_track_b": ops_heuristics,
        "analytical_queueing_erlang_c_a_r": erlang_suite,
        "classical_clinical_and_biostat_track_a": biostat_summary,
        "multivariate_var_and_tsfm_track_b": var_tsfm_summary,
    }
    (out_dir / "traditional_baselines_summary.json").write_text(json.dumps(full_summary, indent=2))
    logger.info("Traditional & TSFM baselines complete. Summary written to %s", out_dir)


if __name__ == "__main__":
    main()
