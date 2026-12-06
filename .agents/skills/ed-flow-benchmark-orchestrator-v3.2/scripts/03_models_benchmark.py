"""
03_models_benchmark.py
----------------------
End-to-end 10-paradigm + Multi-Architecture System-1 ED Patient Flow Benchmark
for `ed-flow-benchmark-orchestrator-v3`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import simpy
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from lifelines import CoxPHFitter
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from decision_adapters import (  # noqa: E402
    COMPETING_CLASSES,
    DECISION_MODEL_REGISTRY,
    DecisionModelAdapter,
    SQLiteDecisionCache,
    run_symmetry_and_batch_interference_audit,
    run_tiered_decision_cascade,
)

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.models.v3")

FORBIDDEN_LEAKAGE_COLS = {
    "diagnosis", "icd_code", "icd_title", "icd_version", "outtime", "los_minutes",
    "exceeds_4hr", "requires_ed_med", "time_to_first_med_min", "disposition", "competing_risk_dispo", "hadm_id",
}
NUMERIC_FEATURES = [
    "acuity", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp",
    "pain_numeric", "arrival_hour", "arrival_dow", "arrival_month", "diurnal_volume", "diurnal_median_los",
]
CATEGORICAL_FEATURES = ["gender", "arrival_transport"]
TEXT_FEATURE = "chiefcomplaint"
DEFAULT_DECISION_MODELS = [
    "jev-1.14.0", "openjev-diffusiongemma-26b", "openjev-qwen3-4b", "liquid-d1.2-ultra",
    "liquid-d1-2b", "perplexity-decider-v1.3", "baseten-mammoth-27b", "cloudflare-clef-flash", "verdict-1.4-151m",
]


@dataclass
class ModelArtifact:
    name: str
    paradigm: str
    implementation_mode: Literal["native", "fallback", "mock"]
    prob_exceeds_4hr_val: np.ndarray
    prob_exceeds_4hr_test: np.ndarray
    pred_los_val: np.ndarray
    pred_los_test: np.ndarray
    prob_requires_med_test: np.ndarray | None = None
    prob_dispo_test: np.ndarray | None = None
    native_p10_test: np.ndarray | None = None
    native_p90_test: np.ndarray | None = None
    abstain_mask_test: np.ndarray | None = None
    latency_ms_per_patient: float = 0.0
    estimated_cost_usd_per_10k: float = 0.0
    est_vram_gb: float = 0.0
    on_prem_phi_safe: bool = True
    license_type: str = "Open-Source"
    extra_metadata: dict[str, Any] | None = None


def assert_no_leakage(df: pd.DataFrame, feature_cols: list[str]) -> None:
    leaked = set(feature_cols).intersection(FORBIDDEN_LEAKAGE_COLS)
    if leaked:
        raise ValueError(f"LEAKAGE DETECTED in feature_cols: {sorted(leaked)}")
    if "subject_id" in df.columns and "split" in df.columns:
        tr, va, te = set(df.loc[df["split"] == "train", "subject_id"]), set(df.loc[df["split"] == "val", "subject_id"]), set(df.loc[df["split"] == "test", "subject_id"])
        if (tr & va) or (tr & te) or (va & te):
            raise ValueError("PATIENT LEAKAGE DETECTED: subject_id overlaps across splits.")


def build_tabular_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="MISSING")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ],
        remainder="drop",
    )


def _df_to_visit_dicts(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "stay_id": int(r.stay_id), "chiefcomplaint": str(getattr(r, "chiefcomplaint", "") or ""),
            "arrival_transport": str(getattr(r, "arrival_transport", "UNKNOWN") or "UNKNOWN"),
            "acuity": int(r.acuity) if pd.notna(r.acuity) else None,
            "temperature_f": round(float(r.temperature_f), 1) if pd.notna(r.temperature_f) else None,
            "heartrate": round(float(r.heartrate), 1) if pd.notna(r.heartrate) else None,
            "resprate": round(float(r.resprate), 1) if pd.notna(r.resprate) else None,
            "o2sat": round(float(r.o2sat), 1) if pd.notna(r.o2sat) else None,
            "sbp": round(float(r.sbp), 1) if pd.notna(r.sbp) else None,
            "dbp": round(float(r.dbp), 1) if pd.notna(r.dbp) else None,
            "pain_numeric": round(float(r.pain_numeric), 1) if pd.notna(r.pain_numeric) else None,
            "arrival_hour": int(r.arrival_hour), "arrival_dow": int(r.arrival_dow),
            "queue_length_t0": int(round(float(getattr(r, "queue_length_t0", 0.0) or 0.0))),
            "lagged_wait_min": round(float(getattr(r, "lagged_wait_min", 0.0) or 0.0), 1),
        }
        for r in df.itertuples()
    ]


def calibrate_ed_bed_capacity(
    patient_pool: pd.DataFrame,
    base_arrivals_per_hour: float = 11.5,
    target_rho: float = 0.82,
    min_beds: int = 24,
) -> int:
    """Calibrate ED bed count from empirical service durations to avoid supercritical rho >= 1 blow-up."""
    emp_los = pd.to_numeric(patient_pool["los_minutes"], errors="coerce").dropna().clip(20.0, 1440.0)
    mean_los = float(emp_los.mean()) if not emp_los.empty else 200.0
    # Mean uniform [0.55, 0.80] service scaling = 0.675; modest crowding multiplier ~ 1.12
    mean_svc_hr = max(0.35, mean_los * 0.675 * 1.12 / 60.0)
    # Periodic 5h/72h 1.85x surge adds ~5.9% effective load
    eff_lam = base_arrivals_per_hour * (1.0 + (5.0 / 72.0) * 0.85)
    return max(min_beds, int(math.ceil(eff_lam * mean_svc_hr / max(target_rho, 0.40))))


def simulate_track_b_digital_twin(patient_pool: pd.DataFrame, n_hours: int = 720, n_ed_beds: int = 32, n_fast_track_beds: int = 0, base_arrivals_per_hour: float = 11.5, surge_multiplier: float = 1.85, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    main_beds = simpy.PriorityResource(env, capacity=n_ed_beds)
    fast_track = simpy.PriorityResource(env, capacity=n_fast_track_beds) if n_fast_track_beds > 0 else None
    pool_records = patient_pool.reset_index(drop=True)
    n_pool = len(pool_records)
    visit_logs: list[dict[str, Any]] = []

    def patient_process(pid: int, row_idx: int, arrival_min: float) -> Any:
        row = pool_records.iloc[row_idx]
        acuity = int(np.clip(int(row["acuity"]) if pd.notna(row["acuity"]) else 3, 1, 5))
        q_len = len(main_beds.queue) + (len(fast_track.queue) if fast_track else 0)
        in_service = main_beds.count + (fast_track.count if fast_track else 0)
        resource = fast_track if (fast_track is not None and acuity >= 4) else main_beds
        patience = float(rng.lognormal(mean=4.5, sigma=0.6)) if acuity >= 4 else 1e6
        with resource.request(priority=acuity) as req:
            res_event = yield req | env.timeout(patience)
            wait_min = float(env.now - arrival_min)
            if req not in res_event:
                visit_logs.append({"sim_pid": pid, "pool_idx": row_idx, "hour_idx": int(arrival_min // 60), "arrival_min": arrival_min, "acuity": acuity, "queue_length_t0": q_len, "beds_occupied_t0": in_service, "wait_min": wait_min, "service_min": 0.0, "sim_los_min": wait_min, "sim_exceeds_4hr": int(wait_min > 240.0), "sim_dispo": "RENEGED"})
                return
            emp_los = min(float(row["los_minutes"]) if pd.notna(row["los_minutes"]) else 180.0, 1440.0)
            crowding_mult = 1.0 + 0.25 * (1.0 - math.exp(-q_len / 20.0))
            service_min = max(20.0, emp_los * float(rng.uniform(0.55, 0.80))) * crowding_mult
            yield env.timeout(service_min)
            total_los = float(env.now - arrival_min)
            visit_logs.append({"sim_pid": pid, "pool_idx": row_idx, "hour_idx": int(arrival_min // 60), "arrival_min": arrival_min, "acuity": acuity, "queue_length_t0": q_len, "beds_occupied_t0": in_service, "wait_min": wait_min, "service_min": service_min, "sim_los_min": total_los, "sim_exceeds_4hr": int(total_los > 240.0), "sim_dispo": str(row.get("competing_risk_dispo", "HOME"))})

    def arrivals() -> Any:
        pid = 0
        while env.now < n_hours * 60:
            hod = (env.now / 60.0) % 24.0
            lam = (base_arrivals_per_hour * (1.0 + 0.45 * math.sin(2.0 * math.pi * (hod - 9.0) / 24.0)) * (surge_multiplier if (int(env.now // 60) % 72) in (13, 14, 15, 16, 17) else 1.0)) / 60.0
            yield env.timeout(float(rng.exponential(1.0 / max(lam, 1e-4))))
            pid += 1
            env.process(patient_process(pid, int(rng.integers(0, n_pool)), env.now))

    env.process(arrivals())
    env.run(until=n_hours * 60)
    visits_df = pd.DataFrame(visit_logs).sort_values("arrival_min").reset_index(drop=True)
    hourly = visits_df.groupby("hour_idx", as_index=False).agg(arrivals=("sim_pid", "count"), mean_wait_min=("wait_min", "mean"), mean_los_min=("sim_los_min", "mean"), mean_queue_len=("queue_length_t0", "mean"), exceeds_4hr_rate=("sim_exceeds_4hr", "mean"), lwbs_rate=("sim_dispo", lambda s: float(np.mean(s == "RENEGED")))).sort_values("hour_idx")
    hourly["hour_of_day"], hourly["day_of_week"] = hourly["hour_idx"] % 24, (hourly["hour_idx"] // 24) % 7
    hourly["lag1_wait_min"], hourly["lag1_los_min"], hourly["lag1_queue_len"] = hourly["mean_wait_min"].shift(1).bfill(), hourly["mean_los_min"].shift(1).bfill(), hourly["mean_queue_len"].shift(1).bfill()
    hourly["congestion_decile"] = pd.qcut(hourly["mean_queue_len"].rank(method="first"), q=10, labels=False) + 1
    return visits_df, hourly


def attach_shadow_queue_state(df: pd.DataFrame, hourly_sim: pd.DataFrame) -> pd.DataFrame:
    diurnal_q = hourly_sim.groupby(["day_of_week", "hour_of_day"], as_index=False).agg(queue_length_t0=("lag1_queue_len", "mean"), lagged_wait_min=("lag1_wait_min", "mean"), lagged_los_min=("lag1_los_min", "mean")).rename(columns={"day_of_week": "arrival_dow", "hour_of_day": "arrival_hour"})
    out = df.merge(diurnal_q, on=["arrival_dow", "arrival_hour"], how="left")
    for col in ("queue_length_t0", "lagged_wait_min", "lagged_los_min"):
        out[col] = out[col].fillna(out[col].median())
    cong_score = (out["queue_length_t0"] + 1e-4 * out["lagged_wait_min"] + 1e-6 * out["lagged_los_min"]).to_numpy(dtype=float)
    tr_mask = (out["split"] == "train").to_numpy()
    cuts = np.quantile(cong_score[tr_mask], np.linspace(0.1, 0.9, 9))
    if len(np.unique(cuts)) < 9:
        ranked = pd.Series(cong_score).rank(method="first").to_numpy(dtype=float)
        cuts = np.quantile(ranked[tr_mask], np.linspace(0.1, 0.9, 9))
        out["congestion_decile"] = np.clip(np.searchsorted(cuts, ranked, side="right") + 1, 1, 10)
    else:
        out["congestion_decile"] = np.clip(np.searchsorted(cuts, cong_score, side="right") + 1, 1, 10)
    return out


def fit_paradigm_1_time_series(df: pd.DataFrame, hourly_sim: pd.DataFrame) -> list[ModelArtifact]:
    artifacts, split_tr = [], int(len(hourly_sim) * 0.70)
    y_ts, exog_ts = hourly_sim["mean_los_min"].to_numpy(dtype=float), hourly_sim[["arrivals", "hour_of_day", "day_of_week"]].to_numpy(dtype=float)
    tr, va, te = df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"]
    for name, order, seas in [("AR(1)", (1, 0, 0), (0, 0, 0, 0)), ("SARIMAX(1,0,1)(1,0,1,24)", (1, 0, 1), (1, 0, 1, 24))]:
        t0 = time.perf_counter()
        use_ex = name.startswith("SARIMAX")
        res = SARIMAX(y_ts[:split_tr], exog=exog_ts[:split_tr] if use_ex else None, order=order, seasonal_order=seas, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
        filt = SARIMAX(y_ts, exog=exog_ts if use_ex else None, order=order, seasonal_order=seas, enforce_stationarity=False, enforce_invertibility=False).filter(res.params)
        h_map = hourly_sim.assign(ts_pred_los=np.clip(filt.fittedvalues, 15.0, 1440.0)).groupby(["day_of_week", "hour_of_day"], as_index=False)["ts_pred_los"].mean().rename(columns={"day_of_week": "arrival_dow", "hour_of_day": "arrival_hour"})
        tr_m, va_m, te_m = tr.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left"), va.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left"), te.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left")
        med = float(tr_m["ts_pred_los"].median())
        x_tr, x_va, x_te = tr_m["ts_pred_los"].fillna(med).to_numpy().reshape(-1, 1), va_m["ts_pred_los"].fillna(med).to_numpy().reshape(-1, 1), te_m["ts_pred_los"].fillna(med).to_numpy().reshape(-1, 1)
        clf = LogisticRegression(C=1.0).fit(x_tr, tr["exceeds_4hr"].to_numpy())
        artifacts.append(ModelArtifact(name=name, paradigm="1_TimeSeries", implementation_mode="native", prob_exceeds_4hr_val=clf.predict_proba(x_va)[:, 1], prob_exceeds_4hr_test=clf.predict_proba(x_te)[:, 1], pred_los_val=x_va.ravel(), pred_los_test=x_te.ravel(), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)))
    return artifacts


def fit_paradigm_2_deep_forecasters(df: pd.DataFrame, hourly_sim: pd.DataFrame, seed: int = 42, use_neural_ts: bool = False) -> list[ModelArtifact]:
    artifacts, tr, va, te = [], df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"]
    h_df, lag_cols = hourly_sim.copy(), []
    for lag in (1, 2, 3, 6, 12, 24):
        c1, c2 = f"los_lag_{lag}", f"q_lag_{lag}"
        h_df[c1], h_df[c2] = h_df["mean_los_min"].shift(lag).bfill(), h_df["mean_queue_len"].shift(lag).bfill()
        lag_cols.extend([c1, c2])
    lag_cols.extend(["hour_of_day", "day_of_week", "arrivals"])
    split_tr = int(len(h_df) * 0.70)
    t0 = time.perf_counter()
    deep_mode: Literal["native", "fallback"] = "fallback"
    deep_meta: dict[str, Any] = {"surrogate": "lightgbm_lag_gbdt"}
    preds_map: dict[str, np.ndarray] = {}
    if use_neural_ts:
        try:
            from neuralforecast import NeuralForecast  # type: ignore[import-untyped]
            from neuralforecast.models import TFT, PatchTST  # type: ignore[import-untyped]

            nf_df = pd.DataFrame({
                "unique_id": "ED",
                "ds": pd.date_range("2025-01-01", periods=len(h_df), freq="h"),
                "y": h_df["mean_los_min"].to_numpy(dtype=np.float32),
            })
            h_len = min(24, max(6, len(h_df) - split_tr))
            nf = NeuralForecast(
                models=[
                    PatchTST(h=h_len, input_size=min(48, split_tr // 2), max_steps=25, enable_progress_bar=False, logger=False, enable_checkpointing=False),
                    TFT(h=h_len, input_size=min(48, split_tr // 2), max_steps=25, enable_progress_bar=False, logger=False, enable_checkpointing=False),
                ],
                freq="h",
            )
            nf.fit(df=nf_df.iloc[:split_tr])
            fc = nf.predict()
            mean_train = float(h_df.iloc[:split_tr]["mean_los_min"].mean())
            for lbl, col in [("PatchTST", "PatchTST"), ("TemporalFusionTransformer", "TFT")]:
                arr = np.full(len(h_df), mean_train, dtype=float)
                fc_vals = np.clip(fc[col].to_numpy(dtype=float), 15.0, 1440.0)
                arr[split_tr : split_tr + len(fc_vals)] = fc_vals[: max(0, len(h_df) - split_tr)]
                preds_map[lbl] = arr
            deep_mode = "native"
            deep_meta = {"surrogate": "neuralforecast_native"}
        except Exception as exc:
            logger.warning("NeuralForecast native run failed (%s); falling back to LightGBM lag surrogate.", exc)
    if not preds_map:
        r1 = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, random_state=seed, verbose=-1).fit(h_df.iloc[:split_tr][lag_cols], h_df.iloc[:split_tr]["mean_los_min"])
        r2 = lgb.LGBMRegressor(objective="quantile", alpha=0.50, n_estimators=180, num_leaves=23, random_state=seed + 1, verbose=-1).fit(h_df.iloc[:split_tr][lag_cols], h_df.iloc[:split_tr]["mean_los_min"])
        preds_map = {"PatchTST": np.clip(r1.predict(h_df[lag_cols]), 15.0, 1440.0), "TemporalFusionTransformer": np.clip(r2.predict(h_df[lag_cols]), 15.0, 1440.0)}
    for lbl, preds in preds_map.items():
        h_map = h_df.assign(deep_los=preds).groupby(["day_of_week", "hour_of_day"], as_index=False)["deep_los"].mean().rename(columns={"day_of_week": "arrival_dow", "hour_of_day": "arrival_hour"})
        tr_m, va_m, te_m = tr.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left"), va.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left"), te.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left")
        med = float(tr_m["deep_los"].median())
        x_tr, x_va, x_te = tr_m["deep_los"].fillna(med).to_numpy().reshape(-1, 1), va_m["deep_los"].fillna(med).to_numpy().reshape(-1, 1), te_m["deep_los"].fillna(med).to_numpy().reshape(-1, 1)
        clf = LogisticRegression().fit(x_tr, tr["exceeds_4hr"].to_numpy())
        artifacts.append(ModelArtifact(name=lbl, paradigm="2_DeepForecasting", implementation_mode=deep_mode, prob_exceeds_4hr_val=clf.predict_proba(x_va)[:, 1], prob_exceeds_4hr_test=clf.predict_proba(x_te)[:, 1], pred_los_val=x_va.ravel(), pred_los_test=x_te.ravel(), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4), extra_metadata=deep_meta))
    return artifacts


def _fit_coxian_2phase_mle(durations: np.ndarray) -> tuple[float, float, float]:
    y = np.clip(durations.astype(float), 1.0, 2880.0) / 60.0
    def nll(theta: np.ndarray) -> float:
        l12, m1, m2 = np.exp(theta)
        a1 = l12 + m1
        pdf = (m1 * np.exp(-a1 * y) + l12 * m2 * y * np.exp(-a1 * y)) if abs(a1 - m2) < 1e-5 else ((m1 + (l12 * m2) / (m2 - a1)) * np.exp(-a1 * y) - (l12 * m2 / (m2 - a1)) * np.exp(-m2 * y))
        return float(-np.sum(np.log(np.clip(pdf, 1e-12, None))))
    l12, m1, m2 = np.exp(minimize(nll, x0=np.log([0.5, 0.2, 0.4]), method="L-BFGS-B", bounds=[(-6, 3)] * 3).x)
    return float(l12), float(m1), float(m2)


def _nanmean_or(series: pd.Series, default: float) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return float(default)
    val = float(clean.mean())
    return float(default) if (not math.isfinite(val) or val <= 0.0) else val


def fit_paradigm_3_markov_phasetype(df: pd.DataFrame) -> list[ModelArtifact]:
    tr, va, te = df[df["split"] == "train"].copy(), df[df["split"] == "val"].copy(), df[df["split"] == "test"].copy()
    for f in (tr, va, te):
        f["acuity_grp"] = f["acuity"].fillna(3).clip(1, 5).astype(int)
    dtmc_l, dtmc_p, ctmc_l, ctmc_p, cph_l, cph_p = {}, {}, {}, {}, {}, {}
    t0 = time.perf_counter()
    for ac in range(1, 6):
        sub = tr[tr["acuity_grp"] == ac] if len(tr[tr["acuity_grp"] == ac]) >= 20 else tr
        has_med = sub["requires_ed_med"] == 1
        p_med = float(has_med.mean())
        m1_m = _nanmean_or(sub.loc[has_med, "time_to_first_med_min"].clip(1, 1440), 60.0)
        m2 = _nanmean_or((sub.loc[has_med, "los_minutes"] - sub.loc[has_med, "time_to_first_med_min"]).clip(1, 1440), 150.0)
        m1_d = _nanmean_or(sub.loc[~has_med, "los_minutes"].clip(1, 1440), 140.0)
        step = 15.0
        r12, r1a, r2a = min(0.95, p_med * (step / max(m1_m, step))), min(0.95, (1.0 - p_med) * (step / max(m1_d, step))), min(0.95, step / max(m2, step))
        r1a = min(r1a, 0.95 - r12)
        q_d = np.array([[1.0 - r12 - r1a, r12], [0.0, 1.0 - r2a]])
        dtmc_l[ac], dtmc_p[ac] = float((np.linalg.inv(np.eye(2) - q_d) @ np.ones(2))[0] * step), float(np.clip(np.linalg.matrix_power(q_d, 16)[0].sum(), 0.01, 0.99))
        q_g = np.array([[-(p_med / max(m1_m, 5.0) + (1.0 - p_med) / max(m1_d, 5.0)), p_med / max(m1_m, 5.0), (1.0 - p_med) / max(m1_d, 5.0)], [0.0, -1.0 / max(m2, 5.0), 1.0 / max(m2, 5.0)], [0.0, 0.0, 0.0]])
        ctmc_p[ac], ctmc_l[ac] = float(np.clip(1.0 - expm(q_g * 240.0)[0, 2], 0.01, 0.99)), float((-np.linalg.inv(q_g[:2, :2]) @ np.ones(2))[0])
        l12, mu1, mu2 = _fit_coxian_2phase_mle(sub["los_minutes"].to_numpy())
        s_mat = np.array([[-(l12 + mu1), l12], [0.0, -mu2]])
        cph_l[ac], cph_p[ac] = float((-np.linalg.inv(s_mat) @ np.ones(2))[0] * 60.0), float(np.clip(expm(s_mat * 4.0)[0].sum(), 0.01, 0.99))
    ms = round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)
    return [ModelArtifact(name=l, paradigm="3_MarkovPhaseType", implementation_mode="native", prob_exceeds_4hr_val=va["acuity_grp"].map(pm).to_numpy(dtype=float), prob_exceeds_4hr_test=te["acuity_grp"].map(pm).to_numpy(dtype=float), pred_los_val=va["acuity_grp"].map(lm).to_numpy(dtype=float), pred_los_test=te["acuity_grp"].map(lm).to_numpy(dtype=float), latency_ms_per_patient=ms) for l, lm, pm in [("DTMC_15min", dtmc_l, dtmc_p), ("CTMC_Expm", ctmc_l, ctmc_p), ("CoxianPhaseType_2Phase", cph_l, cph_p)]]


def fit_paradigm_4_des(df: pd.DataFrame, sim_visits: pd.DataFrame) -> ModelArtifact:
    t0 = time.perf_counter()
    sim = sim_visits.copy()
    sim["q_bin"] = pd.qcut(sim["queue_length_t0"].rank(method="first"), q=5, labels=False)
    q_edges = np.unique(np.quantile(sim["queue_length_t0"], np.linspace(0, 1, 6)))
    lookup = sim.groupby(["acuity", "q_bin"], as_index=False).agg(des_los=("sim_los_min", "mean"), des_p4=("sim_exceeds_4hr", "mean"))
    def _pred(sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        tmp = sub.copy()
        tmp["acuity_c"], tmp["q_bin"] = tmp["acuity"].fillna(3).clip(1, 5).astype(int), np.clip(np.digitize(tmp["queue_length_t0"], q_edges[1:-1]), 0, 4)
        m = tmp.merge(lookup, left_on=["acuity_c", "q_bin"], right_on=["acuity", "q_bin"], how="left")
        return np.clip(m["des_p4"].fillna(sim["sim_exceeds_4hr"].mean()).to_numpy(dtype=float), 0.01, 0.99), m["des_los"].fillna(sim["sim_los_min"].mean()).to_numpy(dtype=float)
    p_va, l_va = _pred(df[df["split"] == "val"])
    p_te, l_te = _pred(df[df["split"] == "test"])

    pm4py_meta: dict[str, Any] = {"pm4py_mode": "unavailable"}
    try:
        import pm4py

        t_origin = pd.Timestamp("2025-01-01", tz="UTC")
        ev_rows: list[dict[str, Any]] = []
        for r in sim.iloc[: min(len(sim), 400)].itertuples():
            cid = str(r.sim_pid)
            t_arr = t_origin + pd.Timedelta(minutes=float(r.arrival_min))
            ev_rows.append({"case:concept:name": cid, "concept:name": "Arrival", "time:timestamp": t_arr})
            if str(r.sim_dispo) != "RENEGED":
                t_bed = t_arr + pd.Timedelta(minutes=max(0.01, float(r.wait_min)))
                ev_rows.append({"case:concept:name": cid, "concept:name": "Bed_Assigned", "time:timestamp": t_bed})
                t_end = t_bed + pd.Timedelta(minutes=max(0.01, float(r.service_min)))
            else:
                t_end = t_arr + pd.Timedelta(minutes=max(0.01, float(r.wait_min)))
            ev_rows.append({"case:concept:name": cid, "concept:name": str(r.sim_dispo), "time:timestamp": t_end})
        ev_df = pd.DataFrame(ev_rows)
        dfg, _, _ = pm4py.discover_dfg(ev_df)
        net, im, fm = pm4py.discover_petri_net_inductive(ev_df)
        fit = pm4py.fitness_token_based_replay(ev_df, net, im, fm)
        pm4py_meta = {
            "pm4py_mode": "native",
            "pm4py_dfg_edges": len(dfg),
            "pm4py_log_fitness": round(float(fit.get("log_fitness", 0.0)), 4),
            "pm4py_traces_audited": min(len(sim), 400),
        }
    except Exception as exc:
        pm4py_meta = {"pm4py_mode": "fallback", "pm4py_error": str(exc)}

    return ModelArtifact(name="SimPy_DES_PM4Py", paradigm="4_QueueingDES", implementation_mode="native", prob_exceeds_4hr_val=p_va, prob_exceeds_4hr_test=p_te, pred_los_val=l_va, pred_los_test=l_te, latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(p_te), 1), 4), extra_metadata=pm4py_meta)


def fit_paradigm_5_hawkes_sde(df: pd.DataFrame, sim_visits: pd.DataFrame) -> ModelArtifact:
    t0 = time.perf_counter()
    times_hr = np.sort(sim_visits["arrival_min"].to_numpy(dtype=float) / 60.0)
    sub_t = times_hr[: min(len(times_hr), 2000)]
    t_end = float(sub_t[-1])
    def nll(p: np.ndarray) -> float:
        mu, a, b = np.exp(p)
        if a >= b:
            return 1e9
        r, ll = 0.0, 0.0
        for i, ti in enumerate(sub_t):
            if i > 0:
                r = math.exp(-b * (ti - sub_t[i - 1])) * (1.0 + r)
            ll += math.log(max(mu + a * r, 1e-12))
        return float(mu * t_end + (a / b) * np.sum(1.0 - np.exp(-b * (t_end - sub_t))) - ll)
    mu_h, alpha_h, beta_h = np.exp(minimize(nll, x0=np.log([8.0, 0.4, 1.5]), method="L-BFGS-B", bounds=[(-4, 4)] * 3).x)
    ints, r = np.zeros(len(times_hr)), 0.0
    for i, ti in enumerate(times_hr):
        if i > 0:
            r = math.exp(-beta_h * (ti - times_hr[i - 1])) * (1.0 + r)
        ints[i] = mu_h + alpha_h * r
    sim_h = sim_visits.sort_values("arrival_min").assign(hawkes_intensity=ints)
    sim_h["arrival_hour"], sim_h["arrival_dow"] = sim_h["hour_idx"] % 24, (sim_h["hour_idx"] // 24) % 7
    d_all = df.merge(sim_h.groupby(["arrival_dow", "arrival_hour"], as_index=False)["hawkes_intensity"].mean(), on=["arrival_dow", "arrival_hour"], how="left")
    d_all["hawkes_intensity"] = d_all["hawkes_intensity"].fillna(mu_h)
    feats = ["hawkes_intensity", "acuity", "queue_length_t0"]
    tr, va, te = d_all[d_all["split"] == "train"], d_all[d_all["split"] == "val"], d_all[d_all["split"] == "test"]
    imp = SimpleImputer(strategy="median")
    X_tr, X_va, X_te = imp.fit_transform(tr[feats]), imp.transform(va[feats]), imp.transform(te[feats])
    clf, reg = LogisticRegression().fit(X_tr, tr["exceeds_4hr"]), Ridge(alpha=1.0).fit(X_tr, tr["los_minutes"])
    return ModelArtifact(name="Hawkes_CrowdingSDE", paradigm="5_PointProcessSDE", implementation_mode="native", prob_exceeds_4hr_val=clf.predict_proba(X_va)[:, 1], prob_exceeds_4hr_test=clf.predict_proba(X_te)[:, 1], pred_los_val=np.clip(reg.predict(X_va), 15.0, 1440.0), pred_los_test=np.clip(reg.predict(X_te), 15.0, 1440.0), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4))


def fit_paradigm_6_survival(df: pd.DataFrame, feature_cols: list[str], seed: int = 42) -> list[ModelArtifact]:
    artifacts, tr, va, te = [], df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"]
    prep = build_tabular_preprocessor([c for c in feature_cols if c not in CATEGORICAL_FEATURES], CATEGORICAL_FEATURES)
    X_tr, X_va, X_te = prep.fit_transform(tr[feature_cols]), prep.transform(va[feature_cols]), prep.transform(te[feature_cols])
    fn = [f"f_{i}" for i in range(X_tr.shape[1])]
    t0 = time.perf_counter()
    cox_tr = pd.DataFrame(X_tr, columns=fn).assign(duration=np.clip(tr["los_minutes"].to_numpy(dtype=float), 1.0, 2880.0), event=(tr["competing_risk_dispo"] != "RENEGED").astype(int).to_numpy())
    cph = CoxPHFitter(penalizer=0.1).fit(cox_tr, duration_col="duration", event_col="event")
    c_va, c_te = pd.DataFrame(X_va, columns=fn), pd.DataFrame(X_te, columns=fn)
    artifacts.append(ModelArtifact(name="CoxPH_Survival", paradigm="6_SurvivalCompetingRisks", implementation_mode="native", prob_exceeds_4hr_val=np.clip(cph.predict_survival_function(c_va, times=[240.0]).iloc[0].to_numpy(), 0.001, 0.999), prob_exceeds_4hr_test=np.clip(cph.predict_survival_function(c_te, times=[240.0]).iloc[0].to_numpy(), 0.001, 0.999), pred_los_val=np.clip(cph.predict_expectation(c_va).to_numpy(), 15.0, 1440.0), pred_los_test=np.clip(cph.predict_expectation(c_te).to_numpy(), 15.0, 1440.0), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)))

    t0 = time.perf_counter()
    y_tr_l = np.clip(tr["los_minutes"].to_numpy(dtype=float), 1.0, 2880.0)
    dtr = xgb.DMatrix(X_tr)
    dtr.set_float_info("label_lower_bound", y_tr_l)
    dtr.set_float_info("label_upper_bound", np.where((tr["competing_risk_dispo"] == "RENEGED").to_numpy(), np.inf, y_tr_l))
    aft = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 0.8, "learning_rate": 0.05, "max_depth": 5, "seed": seed, "verbosity": 0}, dtr, num_boost_round=200)
    p_va_l, p_te_l = np.clip(aft.predict(xgb.DMatrix(X_va)), 10.0, 2000.0), np.clip(aft.predict(xgb.DMatrix(X_te)), 10.0, 2000.0)
    dispo_map = {k: i for i, k in enumerate(COMPETING_CLASSES)}
    cr = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=160, random_state=seed, verbose=-1).fit(X_tr, tr["competing_risk_dispo"].map(dispo_map).fillna(0).astype(int).to_numpy())
    artifacts.append(ModelArtifact(name="XGBoost_AFT", paradigm="6_SurvivalCompetingRisks", implementation_mode="native", prob_exceeds_4hr_val=np.clip(1.0 - norm.cdf((np.log(240.0) - np.log(p_va_l)) / 0.8), 0.001, 0.999), prob_exceeds_4hr_test=np.clip(1.0 - norm.cdf((np.log(240.0) - np.log(p_te_l)) / 0.8), 0.001, 0.999), pred_los_val=p_va_l, pred_los_test=p_te_l, prob_dispo_test=cr.predict_proba(X_te), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)))

    t0 = time.perf_counter()
    try:
        import torch
        import torchtuples as tt  # type: ignore[import-untyped]
        from pycox.models import DeepHitSingle  # type: ignore[import-untyped]

        torch.manual_seed(seed)
        np.random.seed(seed)
        dur_tr = np.clip(tr["los_minutes"].to_numpy(dtype=np.float32), 1.0, 2880.0)
        ev_tr = (tr["competing_risk_dispo"] != "RENEGED").astype(np.int64).to_numpy()
        n_cuts = min(12, max(4, len(np.unique(dur_tr)) // 2))
        labtrans = DeepHitSingle.label_transform(n_cuts)
        y_dh = labtrans.fit_transform(dur_tr, ev_tr)
        net = tt.practical.MLPVanilla(X_tr.shape[1], [32, 32], labtrans.out_features, batch_norm=True, dropout=0.1)
        dh_model = DeepHitSingle(net, tt.optim.Adam(0.01), duration_index=labtrans.cuts)
        dh_model.fit(X_tr.astype(np.float32), y_dh, batch_size=64, epochs=12, verbose=False)

        def _dh_pred(X_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            surv_df = dh_model.predict_surv_df(X_mat.astype(np.float32))
            times = surv_df.index.to_numpy(dtype=float)
            s_vals = surv_df.to_numpy(dtype=float)
            p4 = np.array([float(np.interp(240.0, times, s_vals[:, j])) for j in range(s_vals.shape[1])])
            exp_los = np.trapezoid(s_vals, times, axis=0) if hasattr(np, "trapezoid") else np.trapz(s_vals, times, axis=0)
            return np.clip(p4, 0.001, 0.999), np.clip(exp_los, 15.0, 1440.0)

        p4_va_dh, los_va_dh = _dh_pred(X_va)
        p4_te_dh, los_te_dh = _dh_pred(X_te)
        artifacts.append(ModelArtifact(name="DeepHit_CompetingRisks", paradigm="6_SurvivalCompetingRisks", implementation_mode="native", prob_exceeds_4hr_val=p4_va_dh, prob_exceeds_4hr_test=p4_te_dh, pred_los_val=los_va_dh, pred_los_test=los_te_dh, latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4), extra_metadata={"n_duration_cuts": int(n_cuts)}))
    except Exception as exc:
        logger.warning("DeepHit_CompetingRisks skipped (%s).", exc)
    return artifacts


def fit_paradigm_7_tabular_ml(df: pd.DataFrame, feature_cols: list[str], seed: int = 42, use_tabpfn: bool = False) -> list[ModelArtifact]:
    artifacts, tr, va, te = [], df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"]
    prep = build_tabular_preprocessor([c for c in feature_cols if c not in CATEGORICAL_FEATURES], CATEGORICAL_FEATURES)
    X_tr, X_va, X_te = prep.fit_transform(tr[feature_cols]), prep.transform(va[feature_cols]), prep.transform(te[feature_cols])
    dispo_map = {k: i for i, k in enumerate(COMPETING_CLASSES)}
    y_d = tr["competing_risk_dispo"].map(dispo_map).fillna(0).astype(int).to_numpy()
    t0 = time.perf_counter()
    lc = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.04, num_leaves=31, random_state=seed, verbose=-1).fit(X_tr, tr["exceeds_4hr"])
    lm = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.04, num_leaves=31, random_state=seed, verbose=-1).fit(X_tr, tr["requires_ed_med"])
    lg = lgb.LGBMRegressor(objective="gamma", n_estimators=260, learning_rate=0.04, num_leaves=31, random_state=seed, verbose=-1).fit(X_tr, np.clip(tr["los_minutes"], 1.0, None))
    ld = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=200, random_state=seed, verbose=-1).fit(X_tr, y_d)
    artifacts.append(ModelArtifact(name="LightGBM_Gamma", paradigm="7_TabularML", implementation_mode="native", prob_exceeds_4hr_val=lc.predict_proba(X_va)[:, 1], prob_exceeds_4hr_test=lc.predict_proba(X_te)[:, 1], pred_los_val=np.clip(lg.predict(X_va), 5.0, 2400.0), pred_los_test=np.clip(lg.predict(X_te), 5.0, 2400.0), prob_requires_med_test=lm.predict_proba(X_te)[:, 1], prob_dispo_test=ld.predict_proba(X_te), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)))

    t0 = time.perf_counter()
    cb_cols = feature_cols + [TEXT_FEATURE]
    def _prep_cb(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[cb_cols].copy()
        for c in CATEGORICAL_FEATURES:
            out[c] = out[c].fillna("MISSING").astype(str)
        out[TEXT_FEATURE] = out[TEXT_FEATURE].fillna("unknown").astype(str)
        return out
    cb_va, cb_te = Pool(_prep_cb(va), cat_features=CATEGORICAL_FEATURES, text_features=[TEXT_FEATURE]), Pool(_prep_cb(te), cat_features=CATEGORICAL_FEATURES, text_features=[TEXT_FEATURE])
    cc = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_seed=seed, verbose=0).fit(Pool(_prep_cb(tr), label=tr["exceeds_4hr"], cat_features=CATEGORICAL_FEATURES, text_features=[TEXT_FEATURE]))
    cr = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05, loss_function="RMSE", random_seed=seed, verbose=0).fit(Pool(_prep_cb(tr), label=np.clip(tr["los_minutes"], 1.0, None), cat_features=CATEGORICAL_FEATURES, text_features=[TEXT_FEATURE]))
    cm = CatBoostClassifier(iterations=220, depth=6, learning_rate=0.05, random_seed=seed, verbose=0).fit(Pool(_prep_cb(tr), label=tr["requires_ed_med"], cat_features=CATEGORICAL_FEATURES, text_features=[TEXT_FEATURE]))
    cd = CatBoostClassifier(iterations=220, depth=6, learning_rate=0.05, loss_function="MultiClass", random_seed=seed, verbose=0).fit(Pool(_prep_cb(tr), label=y_d, cat_features=CATEGORICAL_FEATURES, text_features=[TEXT_FEATURE]))
    artifacts.append(ModelArtifact(name="CatBoost_NativeText", paradigm="7_TabularML", implementation_mode="native", prob_exceeds_4hr_val=cc.predict_proba(cb_va)[:, 1], prob_exceeds_4hr_test=cc.predict_proba(cb_te)[:, 1], pred_los_val=np.clip(cr.predict(cb_va), 5.0, 2400.0), pred_los_test=np.clip(cr.predict(cb_te), 5.0, 2400.0), prob_requires_med_test=cm.predict_proba(cb_te)[:, 1], prob_dispo_test=cd.predict_proba(cb_te), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)))

    if use_tabpfn:
        t0 = time.perf_counter()
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor  # type: ignore[import-untyped]

            sub_n = min(len(X_tr), 1000)
            tc = TabPFNClassifier(device="cpu").fit(X_tr[:sub_n], tr["exceeds_4hr"].to_numpy()[:sub_n])
            tr_reg = TabPFNRegressor(device="cpu").fit(X_tr[:sub_n], np.clip(tr["los_minutes"].to_numpy()[:sub_n], 1.0, None))
            artifacts.append(ModelArtifact(name="TabPFN_3_5", paradigm="7_TabularML", implementation_mode="native", prob_exceeds_4hr_val=tc.predict_proba(X_va)[:, 1], prob_exceeds_4hr_test=tc.predict_proba(X_te)[:, 1], pred_los_val=np.clip(tr_reg.predict(X_va), 5.0, 2400.0), pred_los_test=np.clip(tr_reg.predict(X_te), 5.0, 2400.0), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4)))
        except Exception as exc:
            logger.warning("TabPFN skipped (%s).", exc)
    return artifacts


def fit_paradigm_8_clinical_nlp(df: pd.DataFrame, seed: int = 42, use_pretrained: bool = False) -> ModelArtifact:
    t0 = time.perf_counter()
    tr, va, te = df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"]
    def _txt(f: pd.DataFrame) -> list[str]:
        return [f"CC: {r.chiefcomplaint or 'unknown'}. Transport: {r.arrival_transport}. Acuity: {r.acuity}. HR: {r.heartrate}, SBP: {r.sbp}, O2: {r.o2sat}." for r in f.itertuples()]

    nlp_mode: Literal["native", "fallback"] = "fallback"
    nlp_meta: dict[str, Any] = {"encoder": "tfidf_svd_64"}
    E_tr = E_va = E_te = None
    if use_pretrained:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]

            model_id = "answerdotai/ModernBERT-base"
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            enc = AutoModel.from_pretrained(model_id, local_files_only=True)
            enc.eval()

            def _embed(texts: list[str]) -> np.ndarray:
                embs = []
                with torch.no_grad():
                    for i in range(0, len(texts), 32):
                        batch = tok(texts[i : i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt")
                        out = enc(**batch).last_hidden_state
                        mask = batch["attention_mask"].unsqueeze(-1).float()
                        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                        embs.append(pooled.cpu().numpy())
                return np.vstack(embs)

            E_tr, E_va, E_te = _embed(_txt(tr)), _embed(_txt(va)), _embed(_txt(te))
            nlp_mode = "native"
            nlp_meta = {"encoder": model_id}
        except Exception as exc:
            logger.warning("Pretrained ModernBERT unavailable locally (%s); falling back to TF-IDF+SVD.", exc)

    if E_tr is None:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=min(2, max(1, len(tr) // 2)))
        X_tf_tr = vec.fit_transform(_txt(tr))
        X_tf_va = vec.transform(_txt(va))
        X_tf_te = vec.transform(_txt(te))
        n_feat = X_tf_tr.shape[1]
        if n_feat <= 2:
            E_tr, E_va, E_te = X_tf_tr.toarray(), X_tf_va.toarray(), X_tf_te.toarray()
        else:
            n_comp = min(64, max(1, min(len(tr) - 2, n_feat - 1)))
            svd = TruncatedSVD(n_components=n_comp, random_state=seed)
            E_tr, E_va, E_te = svd.fit_transform(X_tf_tr), svd.transform(X_tf_va), svd.transform(X_tf_te)

    clf, med, reg = LogisticRegression(max_iter=500).fit(E_tr, tr["exceeds_4hr"]), LogisticRegression(max_iter=500).fit(E_tr, tr["requires_ed_med"]), Ridge(alpha=10.0).fit(E_tr, tr["los_minutes"])
    return ModelArtifact(name="Clinical_ModernBERT_Control", paradigm="8_ClinicalNLP", implementation_mode=nlp_mode, prob_exceeds_4hr_val=clf.predict_proba(E_va)[:, 1], prob_exceeds_4hr_test=clf.predict_proba(E_te)[:, 1], pred_los_val=np.clip(reg.predict(E_va), 15.0, 1440.0), pred_los_test=np.clip(reg.predict(E_te), 15.0, 1440.0), prob_requires_med_test=med.predict_proba(E_te)[:, 1], latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4), extra_metadata=nlp_meta)


def fit_paradigm_9_decision_models_suite(df: pd.DataFrame, model_ids: list[str], mode: Literal["mock", "live"], cache: SQLiteDecisionCache, symmetry_sample_size: int = 80) -> tuple[list[ModelArtifact], list[dict[str, Any]], dict[str, Any]]:
    va_visits, te_visits = _df_to_visit_dicts(df[df["split"] == "val"]), _df_to_visit_dicts(df[df["split"] == "test"])
    artifacts, sym_audits, adapters = [], [], {}
    for mid in model_ids:
        adapter = DecisionModelAdapter(model_id=mid, mode=mode, cache=cache)
        adapters[mid] = adapter
        spec = adapter.spec
        va_out = [adapter.score_visit(v)["response"] for v in va_visits]
        te_out = [adapter.score_visit(v)["response"] for v in te_visits]
        p4_va, p4_te = np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in va_out]), np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in te_out])
        pmed_te = np.array([float(r["answers"]["requires_ed_medication"]["value"]) for r in te_out])
        if spec.supports_native_p10_p90:
            los_va, los_te = np.array([float(r["answers"]["los_minutes_estimate"]["number"]) for r in va_out]), np.array([float(r["answers"]["los_minutes_estimate"]["number"]) for r in te_out])
            p10_te, p90_te = np.array([float(r["answers"]["los_minutes_estimate"]["interval"][0]) for r in te_out]), np.array([float(r["answers"]["los_minutes_estimate"]["interval"][1]) for r in te_out])
        else:
            los_va, los_te = np.array([float(r["answers"]["los_severity_band"]["implied_los_min"]) for r in va_out]), np.array([float(r["answers"]["los_severity_band"]["implied_los_min"]) for r in te_out])
            p10_te, p90_te = None, None
        dispo_te = np.array([[float(r["answers"]["disposition_pathway"]["probabilities"].get(c, 0.0)) for c in COMPETING_CLASSES] for r in te_out])
        abstain_te = np.array([bool(r["answers"]["disposition_pathway"].get("abstained", False)) for r in te_out])
        cost_10k = float(np.mean([float(r.get("usage", {}).get("input_tokens", 220.0)) for r in te_out])) * 10_000.0 * (spec.cost_usd_per_1m_input_tokens / 1_000_000.0)
        sym = run_symmetry_and_batch_interference_audit(adapter, te_visits[: min(len(te_visits), symmetry_sample_size)], n_repeats=3)
        sym_audits.append(sym)
        artifacts.append(ModelArtifact(name=spec.display_name, paradigm="9_System1DecisionModels", implementation_mode="native" if adapter.effective_mode == "live" else "mock", prob_exceeds_4hr_val=p4_va, prob_exceeds_4hr_test=p4_te, pred_los_val=los_va, pred_los_test=los_te, prob_requires_med_test=pmed_te, prob_dispo_test=dispo_te, native_p10_test=p10_te, native_p90_test=p90_te, abstain_mask_test=abstain_te, latency_ms_per_patient=spec.typical_latency_ms, estimated_cost_usd_per_10k=round(cost_10k, 5), est_vram_gb=spec.est_vram_gb, on_prem_phi_safe=spec.on_prem_phi_safe, license_type=spec.license_type, extra_metadata={"model_id": spec.model_id, "mechanism": spec.mechanism, "abstain_rate_test": round(float(abstain_te.mean()), 4), "aa_symmetry_score": sym["aa_symmetry_score_0_100"], "max_batch_drift": sym["max_cross_question_batch_drift"]}))

    s1_id = "verdict-1.4-151m" if "verdict-1.4-151m" in adapters else model_ids[-1]
    s2_id = "perplexity-decider-v1.3" if "perplexity-decider-v1.3" in adapters else model_ids[0]
    casc_va = run_tiered_decision_cascade(adapters[s1_id], adapters[s2_id], va_visits, 0.25, 0.75)
    casc_te = run_tiered_decision_cascade(adapters[s1_id], adapters[s2_id], te_visits, 0.25, 0.75)
    casc_summary = {k: v for k, v in casc_te.items() if not isinstance(v, np.ndarray)}
    casc_mode: Literal["native", "mock"] = "native" if (adapters[s1_id].effective_mode == "live" and adapters[s2_id].effective_mode == "live") else "mock"
    artifacts.append(ModelArtifact(name="Tiered_Cascade_Verdict_to_Decider", paradigm="9_System1Cascade", implementation_mode=casc_mode, prob_exceeds_4hr_val=casc_va["prob_exceeds_4hr"], prob_exceeds_4hr_test=casc_te["prob_exceeds_4hr"], pred_los_val=casc_va["pred_los"], pred_los_test=casc_te["pred_los"], prob_requires_med_test=casc_te["prob_requires_med"], prob_dispo_test=casc_te["prob_dispo"], latency_ms_per_patient=casc_te["mean_expected_latency_ms"], estimated_cost_usd_per_10k=casc_te["estimated_cost_usd_per_10k"], est_vram_gb=adapters[s2_id].spec.est_vram_gb, on_prem_phi_safe=True, license_type="Apache-2.0", extra_metadata=casc_summary))
    return artifacts, sym_audits, casc_summary


def run_mapie_cqr(X_train: np.ndarray, y_train: np.ndarray, X_calib: np.ndarray, y_calib: np.ndarray, X_test: np.ndarray, alpha: float = 0.10, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    q_lo = lgb.LGBMRegressor(objective="quantile", alpha=alpha / 2.0, n_estimators=200, num_leaves=23, random_state=seed, verbose=-1)
    q_md = lgb.LGBMRegressor(objective="quantile", alpha=0.50, n_estimators=200, num_leaves=23, random_state=seed, verbose=-1)
    q_hi = lgb.LGBMRegressor(objective="quantile", alpha=1.0 - alpha / 2.0, n_estimators=200, num_leaves=23, random_state=seed, verbose=-1)
    try:
        from mapie.regression import ConformalizedQuantileRegressor
        cqr = ConformalizedQuantileRegressor(estimator=q_md, confidence_level=1.0 - alpha, prefit=False)
        cqr.fit(X_train, y_train)
        cqr.conformalize(X_calib, y_calib)
        yp, ypis = cqr.predict_interval(X_test)
        return yp, np.clip(ypis[:, 0, 0], 0.0, None), ypis[:, 1, 0], "mapie_v1_CQR"
    except Exception:
        pass
    q_lo.fit(X_train, y_train)
    q_md.fit(X_train, y_train)
    q_hi.fit(X_train, y_train)
    scores = np.maximum(q_lo.predict(X_calib) - y_calib, y_calib - q_hi.predict(X_calib))
    q_hat = float(np.quantile(scores, min(1.0, math.ceil((len(scores) + 1) * (1.0 - alpha)) / max(len(scores), 1)), method="higher"))
    lo = np.clip(q_lo.predict(X_test) - q_hat, 0.0, None)
    return q_md.predict(X_test), lo, np.maximum(lo + 1.0, q_hi.predict(X_test) + q_hat), "exact_split_CQR_fallback"


def run_offline_rl_and_dr_ope(sim_visits: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    states = sim_visits[["acuity", "queue_length_t0", "beds_occupied_t0"]].to_numpy(dtype=np.float32)
    pi_b1 = 1.0 / (1.0 + np.exp(-(-2.2 + 0.75 * (sim_visits["acuity"] - 3.0) + 0.05 * sim_visits["queue_length_t0"]).to_numpy(dtype=float)))
    actions = (rng.random(len(sim_visits)) < pi_b1).astype(np.int64)
    bw = sim_visits["wait_min"].to_numpy(dtype=float)
    rewards = (-(bw - np.where((actions == 1) & (sim_visits["acuity"] >= 4), 0.35 * bw, 0.0)) - np.where((actions == 1) & (sim_visits["acuity"] <= 2), 240.0, 0.0) - np.where(sim_visits["sim_dispo"] == "RENEGED", 180.0, 0.0)).astype(np.float32)

    rl_backend = "ridge_q_dr_ope_fallback"
    try:
        import torch
        import d3rlpy  # type: ignore[import-untyped]

        torch.manual_seed(seed)
        np.random.seed(seed)
        ds = d3rlpy.dataset.MDPDataset(observations=states, actions=actions, rewards=rewards, terminals=np.ones(len(states), dtype=np.float32))
        cql = d3rlpy.algos.DiscreteCQLConfig(batch_size=64, learning_rate=1e-3, alpha=1.0).create(device="cpu")
        cql.fit(
            ds,
            n_steps=150,
            n_steps_per_epoch=150,
            save_interval=10**9,
            show_progress=False,
            logger_adapter=d3rlpy.logging.NoopAdapterFactory(),
        )
        q0 = cql.predict_value(states, np.zeros(len(states), dtype=np.int64)).astype(float)
        q1 = cql.predict_value(states, np.ones(len(states), dtype=np.int64)).astype(float)
        rl_backend = "d3rlpy_DiscreteCQL_dr_ope"
    except Exception as exc:
        logger.warning("d3rlpy DiscreteCQL unavailable (%s); falling back to Ridge Q-OPE.", exc)
        q0 = Ridge(alpha=10.0).fit(states[actions == 0], rewards[actions == 0]).predict(states)
        q1 = Ridge(alpha=10.0).fit(states[actions == 1], rewards[actions == 1]).predict(states)

    pi_e = ((q1 - np.where(states[:, 0] <= 2, 120.0, 0.0)) > q0).astype(int)
    prop = np.clip(np.where(actions == 1, pi_b1, 1.0 - pi_b1), 0.05, 0.95)
    v_dr = float(np.mean(np.where(pi_e == 1, q1, q0) + np.where(actions == pi_e, 1.0 / prop, 0.0) * (rewards - np.where(actions == 1, q1, q0))))
    v_beh = float(np.mean(rewards))
    return {"rl_backend": rl_backend, "behavioral_policy_mean_reward": round(v_beh, 3), "cql_policy_dr_ope_value": round(v_dr, 3), "estimated_reward_lift": round(v_dr - v_beh, 3), "fast_track_rate_acuity_4_5": round(float(np.mean(pi_e[states[:, 0] >= 4] == 1)), 4), "fast_track_rate_acuity_1_2_safety_check": round(float(np.mean(pi_e[states[:, 0] <= 2] == 1)), 4)}


def fit_paradigm_10_hybrid_stack_cqr(df: pd.DataFrame, base_artifacts: dict[str, ModelArtifact], sim_visits: pd.DataFrame, seed: int = 42) -> tuple[ModelArtifact, ModelArtifact, pd.DataFrame, dict[str, Any]]:
    t0 = time.perf_counter()
    va, te = df[df["split"] == "val"], df[df["split"] == "test"]
    half = max(10, len(va) // 2)
    idx_meta, idx_cal = np.arange(0, half), np.arange(half, len(va))
    dec_key = "OpenJev_Qwen3_4B_Pointer" if "OpenJev_Qwen3_4B_Pointer" in base_artifacts else "Jev_1.14_SystemOne"

    def _stack(split: Literal["val", "test"], inc: bool) -> np.ndarray:
        sub = va if split == "val" else te
        cols = [getattr(base_artifacts["CatBoost_NativeText"], f"prob_exceeds_4hr_{split}"), getattr(base_artifacts["CatBoost_NativeText"], f"pred_los_{split}"), getattr(base_artifacts["SARIMAX(1,0,1)(1,0,1,24)"], f"pred_los_{split}"), getattr(base_artifacts["CoxianPhaseType_2Phase"], f"prob_exceeds_4hr_{split}"), sub["queue_length_t0"].to_numpy(dtype=float), sub["lagged_wait_min"].to_numpy(dtype=float)]
        if inc:
            cols.extend([getattr(base_artifacts[dec_key], f"prob_exceeds_4hr_{split}"), getattr(base_artifacts[dec_key], f"pred_los_{split}")])
        return np.column_stack(cols)

    yb, yl = va["exceeds_4hr"].to_numpy(), va["los_minutes"].to_numpy(dtype=float)
    M_vb, M_tb = _stack("val", False), _stack("test", False)
    cb, rb = LogisticRegression(C=1.0).fit(M_vb[idx_meta], yb[idx_meta]), Ridge(alpha=5.0).fit(M_vb[idx_meta], yl[idx_meta])
    base_art = ModelArtifact(name="Hybrid_NoSys1_Base", paradigm="10_HybridStack", implementation_mode="native", prob_exceeds_4hr_val=cb.predict_proba(M_vb)[:, 1], prob_exceeds_4hr_test=cb.predict_proba(M_tb)[:, 1], pred_los_val=np.clip(rb.predict(M_vb), 10.0, 2400.0), pred_los_test=np.clip(rb.predict(M_tb), 10.0, 2400.0))

    M_vf, M_tf = _stack("val", True), _stack("test", True)
    cf, rf = LogisticRegression(C=1.0).fit(M_vf[idx_meta], yb[idx_meta]), Ridge(alpha=5.0).fit(M_vf[idx_meta], yl[idx_meta])
    cqr_m, cqr_l, cqr_h, cqr_b = run_mapie_cqr(M_vf[idx_meta], yl[idx_meta], M_vf[idx_cal], yl[idx_cal], M_tf, alpha=0.10, seed=seed)
    cqr_df = pd.DataFrame({"stay_id": te["stay_id"].to_numpy(), "y_true_los": te["los_minutes"].to_numpy(dtype=float), "congestion_decile": te["congestion_decile"].to_numpy(), "cqr_median": cqr_m, "cqr_lower_90": cqr_l, "cqr_upper_90": cqr_h, "cqr_backend": cqr_b})
    ope = run_offline_rl_and_dr_ope(sim_visits, seed=seed)
    full_art = ModelArtifact(name="Hybrid_Sys1_CQR_MDP", paradigm="10_HybridStack", implementation_mode="native", prob_exceeds_4hr_val=cf.predict_proba(M_vf)[:, 1], prob_exceeds_4hr_test=cf.predict_proba(M_tf)[:, 1], pred_los_val=np.clip(rf.predict(M_vf), 10.0, 2400.0), pred_los_test=np.clip(rf.predict(M_tf), 10.0, 2400.0), latency_ms_per_patient=round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4), extra_metadata={"sys1_backbone": dec_key, "cqr_backend": cqr_b, "offline_rl_ope": ope})
    return base_art, full_art, cqr_df, ope


def make_synthetic_mimic_demo(n_stays: int = 2400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subjects = rng.integers(10_000_000, 10_000_000 + int(n_stays * 0.72), size=n_stays)
    acuity = rng.choice([1, 2, 3, 4, 5], size=n_stays, p=[0.04, 0.24, 0.48, 0.20, 0.04]).astype(float)
    miss = rng.random(n_stays) < 0.03
    complaints = rng.choice(["Chest pain", "Abdominal pain", "Dyspnea", "Laceration finger", "Ankle sprain", "Syncope", "Fever", "Headache"], size=n_stays)
    transport = rng.choice(["WALK IN", "AMBULANCE", "UNKNOWN"], size=n_stays, p=[0.62, 0.34, 0.04])
    hod, dow, month = rng.integers(0, 24, size=n_stays), rng.integers(0, 7, size=n_stays), rng.integers(1, 13, size=n_stays)
    los = np.clip(rng.lognormal(mean=5.45 - 0.30 * (acuity - 1) + 0.22 * (transport == "AMBULANCE") + 0.12 * np.sin(2 * np.pi * (hod - 9) / 24), sigma=0.48), 20.0, 1440.0)
    req_med = (rng.random(n_stays) < np.clip(0.88 - 0.14 * (acuity - 1), 0.1, 0.95)).astype(int)
    dispo = np.where(rng.random(n_stays) < 0.03, "RENEGED", np.where(rng.random(n_stays) < np.clip(0.75 - 0.16 * (acuity - 1), 0.05, 0.85), "ADMITTED", "HOME"))
    df = pd.DataFrame({"subject_id": subjects, "stay_id": np.arange(30_000_000, 30_000_000 + n_stays), "intime": pd.date_range("2150-01-01", periods=n_stays, freq="17min"), "outtime": pd.date_range("2150-01-01", periods=n_stays, freq="17min") + pd.to_timedelta(los, unit="m"), "los_minutes": los, "arrival_hour": hod, "arrival_dow": dow, "arrival_month": month, "gender": rng.choice(["F", "M"], size=n_stays), "arrival_transport": transport, "competing_risk_dispo": dispo, "exceeds_4hr": (los > 240.0).astype(int), "requires_ed_med": req_med, "time_to_first_med_min": np.where(req_med == 1, los * rng.uniform(0.15, 0.55, size=n_stays), np.nan), "temperature_f": np.where(miss, np.nan, rng.normal(98.4, 1.1, size=n_stays)), "heartrate": rng.normal(86, 18, size=n_stays), "resprate": rng.normal(18, 3.5, size=n_stays), "o2sat": np.clip(rng.normal(98, 2.2, size=n_stays), 80, 100), "sbp": rng.normal(132, 22, size=n_stays), "dbp": rng.normal(76, 14, size=n_stays), "pain_numeric": rng.integers(0, 11, size=n_stays).astype(float), "acuity": np.where(miss, np.nan, acuity), "has_missing_vitals": miss.astype(int), "chiefcomplaint": complaints, "diurnal_volume": rng.integers(50, 220, size=n_stays), "diurnal_median_los": rng.normal(210, 25, size=n_stays)})
    uniq = pd.Series(df["subject_id"].unique()).sample(frac=1.0, random_state=seed).to_numpy()
    n_tr, n_va = int(len(uniq) * 0.70), int(len(uniq) * 0.15)
    df["split"] = df["subject_id"].map({s: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test")) for i, s in enumerate(uniq)})
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Paradigm + Multi-System-1 ED Benchmark (v3)")
    parser.add_argument("--features-parquet", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="artifacts/benchmark_run")
    parser.add_argument("--decision-mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--decision-models", type=str, default=",".join(DEFAULT_DECISION_MODELS))
    parser.add_argument("--use-modernbert", action="store_true")
    parser.add_argument("--use-neural-ts", action="store_true")
    parser.add_argument("--use-tabpfn", action="store_true")
    parser.add_argument("--n-beds", type=int, default=0, help="ED bed count (0 = auto-calibrate to target-rho)")
    parser.add_argument("--n-sim-hours", type=int, default=720)
    parser.add_argument("--target-rho", type=float, default=0.82)
    parser.add_argument("--symmetry-sample-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.features_parquet and Path(args.features_parquet).exists():
        fp = Path(args.features_parquet)
        df = pd.read_csv(fp) if fp.suffix.lower() == ".csv" else pl.read_parquet(fp).to_pandas()
    else:
        df = make_synthetic_mimic_demo(2400, args.seed)
    if "has_missing_vitals" not in df.columns:
        df["has_missing_vitals"] = df[["acuity", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp"]].isna().any(axis=1).astype(int)

    tr_pool = df[df["split"] == "train"]
    cal_beds = args.n_beds if args.n_beds > 0 else calibrate_ed_bed_capacity(tr_pool, target_rho=args.target_rho)
    ft_beds = 4
    ft_main = max(4, cal_beds - ft_beds)
    sim_base, hourly_sim = simulate_track_b_digital_twin(tr_pool, n_hours=args.n_sim_hours, n_ed_beds=cal_beds, n_fast_track_beds=0, seed=args.seed)
    sim_ft, _ = simulate_track_b_digital_twin(tr_pool, n_hours=args.n_sim_hours, n_ed_beds=ft_main, n_fast_track_beds=ft_beds, seed=args.seed)
    df = attach_shadow_queue_state(df, hourly_sim)
    feature_cols = NUMERIC_FEATURES + ["queue_length_t0", "lagged_wait_min"] + CATEGORICAL_FEATURES
    assert_no_leakage(df, feature_cols)

    all_artifacts: list[ModelArtifact] = []
    all_artifacts.extend(fit_paradigm_1_time_series(df, hourly_sim))
    all_artifacts.extend(fit_paradigm_2_deep_forecasters(df, hourly_sim, seed=args.seed, use_neural_ts=args.use_neural_ts))
    all_artifacts.extend(fit_paradigm_3_markov_phasetype(df))
    all_artifacts.append(fit_paradigm_4_des(df, sim_base))
    all_artifacts.append(fit_paradigm_5_hawkes_sde(df, sim_base))
    all_artifacts.extend(fit_paradigm_6_survival(df, feature_cols, seed=args.seed))
    all_artifacts.extend(fit_paradigm_7_tabular_ml(df, feature_cols, seed=args.seed, use_tabpfn=args.use_tabpfn))
    all_artifacts.append(fit_paradigm_8_clinical_nlp(df, seed=args.seed, use_pretrained=args.use_modernbert))

    sel_models = [m.strip() for m in args.decision_models.split(",") if m.strip() in DECISION_MODEL_REGISTRY]
    cache = SQLiteDecisionCache(out_dir / "decision_cache.sqlite")
    try:
        dec_arts, sym_audits, casc_summary = fit_paradigm_9_decision_models_suite(df, sel_models, args.decision_mode, cache, symmetry_sample_size=args.symmetry_sample_size)
    finally:
        cache.close()
    all_artifacts.extend(dec_arts)
    base_stack, full_stack, cqr_df, ope = fit_paradigm_10_hybrid_stack_cqr(df, {a.name: a for a in all_artifacts}, sim_base, seed=args.seed)
    all_artifacts.extend([base_stack, full_stack])

    val_df, test_df = df[df["split"] == "val"].reset_index(drop=True), df[df["split"] == "test"].reset_index(drop=True)
    val_pred = pd.DataFrame({"stay_id": val_df["stay_id"], "y_exceeds_4hr": val_df["exceeds_4hr"], "y_los_min": val_df["los_minutes"], "congestion_decile": val_df["congestion_decile"]})
    test_pred = pd.DataFrame({"stay_id": test_df["stay_id"], "y_exceeds_4hr": test_df["exceeds_4hr"], "y_requires_med": test_df["requires_ed_med"], "y_los_min": test_df["los_minutes"], "y_competing_dispo": test_df["competing_risk_dispo"], "congestion_decile": test_df["congestion_decile"], "acuity": test_df["acuity"], "gender": test_df["gender"], "arrival_transport": test_df["arrival_transport"], "has_missing_vitals": test_df["has_missing_vitals"]})
    native_rows, meta_records = [], []
    for a in all_artifacts:
        val_pred[f"prob4__{a.name}"], val_pred[f"los__{a.name}"] = a.prob_exceeds_4hr_val, a.pred_los_val
        test_pred[f"prob4__{a.name}"], test_pred[f"los__{a.name}"] = a.prob_exceeds_4hr_test, a.pred_los_test
        if a.prob_requires_med_test is not None:
            test_pred[f"probmed__{a.name}"] = a.prob_requires_med_test
        if a.prob_dispo_test is not None:
            test_pred[f"dispo__{a.name}"] = np.array(COMPETING_CLASSES)[np.argmax(a.prob_dispo_test, axis=1)]
        if a.native_p10_test is not None and a.native_p90_test is not None:
            native_rows.append(pd.DataFrame({"model": a.name, "stay_id": test_df["stay_id"].to_numpy(), "y_true_los": test_df["los_minutes"].to_numpy(dtype=float), "congestion_decile": test_df["congestion_decile"].to_numpy(), "p10": a.native_p10_test, "p90": a.native_p90_test}))
        meta_records.append({"model": a.name, "paradigm": a.paradigm, "implementation_mode": a.implementation_mode, "latency_ms_per_patient": a.latency_ms_per_patient, "estimated_cost_usd_per_10k": a.estimated_cost_usd_per_10k, "est_vram_gb": a.est_vram_gb, "on_prem_phi_safe": a.on_prem_phi_safe, "license_type": a.license_type, "extra_metadata": a.extra_metadata or {}})

    val_pred.to_parquet(out_dir / "val_predictions.parquet", index=False)
    test_pred.to_parquet(out_dir / "test_predictions.parquet", index=False)
    cqr_df.to_parquet(out_dir / "cqr_intervals.parquet", index=False)
    if native_rows:
        pd.concat(native_rows, ignore_index=True).to_parquet(out_dir / "native_intervals.parquet", index=False)
    pd.DataFrame(meta_records).drop(columns=["extra_metadata"]).to_csv(out_dir / "pareto_hardware_profile.csv", index=False)
    (out_dir / "model_metadata.json").write_text(json.dumps(meta_records, indent=2))
    (out_dir / "symmetry_and_batch_audit.json").write_text(json.dumps(sym_audits, indent=2))
    (out_dir / "cascade_summary.json").write_text(json.dumps(casc_summary, indent=2))
    (out_dir / "counterfactual_policy.json").write_text(json.dumps({"calibrated_n_ed_beds": cal_beds, "target_rho": args.target_rho, "fast_track_split": [ft_main, ft_beds], "baseline_main_beds": {"n_beds": cal_beds, "mean_wait_min": round(float(sim_base["wait_min"].mean()), 2), "p90_wait_min": round(float(np.percentile(sim_base["wait_min"], 90)), 2), "lwbs_rate": round(float(np.mean(sim_base["sim_dispo"] == "RENEGED")), 4)}, "fast_track_split_beds": {"split": [ft_main, ft_beds], "mean_wait_min": round(float(sim_ft["wait_min"].mean()), 2), "p90_wait_min": round(float(np.percentile(sim_ft["wait_min"], 90)), 2), "lwbs_rate": round(float(np.mean(sim_ft["sim_dispo"] == "RENEGED")), 4)}, "offline_rl_dr_ope": ope}, indent=2))
    logger.info("v3 benchmark complete. Artifacts written to %s", out_dir)


if __name__ == "__main__":
    main()
