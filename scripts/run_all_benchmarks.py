"""
run_all_benchmarks.py
---------------------
Unified End-to-End Orchestrator for `ed-flow-benchmark-orchestrator-v3.2`.

Chains all four stages on ONE canonical patient-disjoint cohort so every
traditional operational/biostatistical baseline, 2026 TSFM, classical ML/survival
model, and multi-architecture System-1 decision model lands in a single unified
TRIPOD+AI leaderboard and report:

  Stage 0: Canonical Cohort Validation / Generation (zero subject_id overlap)
  Stage 1: Traditional OR, Clinical Scores, Biostatistics & TSFM Suite (`02b`)
  Stage 2: 10-Paradigm ML/Survival/DES + 13 System-1 Decision Models (`03`, or
           built-in lite runner when `--allow-lite-fallback` is set in minimal envs)
  Stage 3: Strict 1:1 `stay_id` Merge Layer (`val_predictions`, `test_predictions`,
           `model_metadata.json`, `traditional_track_b_summary.json`, intervals)
  Stage 4: Unified TRIPOD+AI & Decision Index Evaluation (`04_evaluate_tripod_ai.py`)
  Stage 5: Refresh/Export Antigravity Neon Master Prompt (`ANTIGRAVITY_NEON_MASTER_PROMPT.md`)

Usage:
  uv run python scripts/run_all_benchmarks.py \
      --output-dir artifacts/unified_v32_run \
      --decision-mode mock \
      --seed 42
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ed_bench.run_all")

FORBIDDEN_LEAKAGE_COLS = {
    "diagnosis",
    "icd_code",
    "icd_title",
    "icd_version",
}

DEFAULT_DECISION_MODELS = [
    "jev-1.14.0",
    "openjev-diffusiongemma-26b",
    "openjev-qwen3-4b",
    "liquid-d1.2-ultra",
    "liquid-d1-2b",
    "perplexity-decider-v1.3",
    "baseten-mammoth-27b",
    "cloudflare-clef-flash",
    "verdict-1.4-151m",
]


def _read_table(directory: Path, stem: str, required: bool = True) -> pd.DataFrame:
    pq, cs = directory / f"{stem}.parquet", directory / f"{stem}.csv"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            if cs.exists():
                return pd.read_csv(cs)
            raise
    if cs.exists():
        return pd.read_csv(cs)
    if required:
        raise FileNotFoundError(f"Expected {pq} or {cs}")
    return pd.DataFrame()


def _write_table(df: pd.DataFrame, directory: Path, stem: str) -> Path:
    csv_path = directory / f"{stem}.csv"
    df.to_csv(csv_path, index=False)
    pq_path = directory / f"{stem}.parquet"
    try:
        df.to_parquet(pq_path, index=False)
        return pq_path
    except Exception:
        return csv_path


def make_canonical_shared_cohort(n_stays: int = 1800, seed: int = 42) -> pd.DataFrame:
    """Create one canonical patient-disjoint ED cohort shared identically by 02b and 03."""
    rng = np.random.default_rng(seed)
    subjects = rng.integers(10_000_000, 10_000_000 + int(n_stays * 0.72), size=n_stays)
    acuity_true = rng.choice([1, 2, 3, 4, 5], size=n_stays, p=[0.04, 0.24, 0.48, 0.20, 0.04]).astype(float)
    miss = rng.random(n_stays) < 0.03
    complaints = rng.choice(
        ["Chest pain", "Abdominal pain", "Dyspnea", "Laceration finger", "Ankle sprain", "Syncope", "Fever", "Headache"],
        size=n_stays,
    )
    transport = rng.choice(["WALK IN", "AMBULANCE", "UNKNOWN"], size=n_stays, p=[0.62, 0.34, 0.04])
    hod = rng.integers(0, 24, size=n_stays)
    dow = rng.integers(0, 7, size=n_stays)
    month = rng.integers(1, 13, size=n_stays)
    hr = rng.normal(86 + 10 * (3 - acuity_true), 16, size=n_stays)
    sbp = rng.normal(130 - 6 * (3 - acuity_true), 20, size=n_stays)
    o2 = np.clip(rng.normal(97.5 - 1.0 * (acuity_true == 1), 2.1, size=n_stays), 82, 100)
    rr = np.clip(rng.normal(18 + 2.5 * (acuity_true <= 2), 3.5, size=n_stays), 6, 36)
    temp_f = np.where(miss, np.nan, rng.normal(98.5 + 0.4 * (acuity_true <= 2), 1.1, size=n_stays))

    high_kw = np.isin(complaints, ["Chest pain", "Abdominal pain", "Dyspnea", "Syncope"]).astype(float)
    base_mu = (
        5.35
        - 0.30 * (acuity_true - 1)
        + 0.22 * (transport == "AMBULANCE")
        + 0.18 * high_kw
        + 0.008 * np.maximum(hr - 100, 0)
        + 0.12 * np.sin(2 * np.pi * (hod - 9) / 24)
    )
    los = np.clip(rng.lognormal(mean=base_mu, sigma=0.45), 20.0, 1440.0)
    req_med = (rng.random(n_stays) < np.clip(0.88 - 0.14 * (acuity_true - 1) + 0.08 * high_kw, 0.1, 0.96)).astype(int)
    dispo = np.where(
        rng.random(n_stays) < 0.035,
        "RENEGED",
        np.where(rng.random(n_stays) < np.clip(0.75 - 0.16 * (acuity_true - 1), 0.05, 0.85), "ADMITTED", "HOME"),
    )
    intimes = pd.date_range("2150-01-01", periods=n_stays, freq="17min")
    df = pd.DataFrame({
        "subject_id": subjects,
        "stay_id": np.arange(30_000_000, 30_000_000 + n_stays),
        "intime": intimes,
        "outtime": intimes + pd.to_timedelta(los, unit="m"),
        "los_minutes": los,
        "exceeds_4hr": (los > 240.0).astype(int),
        "requires_ed_med": req_med,
        "time_to_first_med_min": np.where(req_med == 1, los * rng.uniform(0.15, 0.55, size=n_stays), np.nan),
        "competing_risk_dispo": dispo,
        "acuity": np.where(miss, np.nan, acuity_true),
        "has_missing_vitals": miss.astype(int),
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
        "chiefcomplaint": complaints,
        "diurnal_volume": rng.integers(50, 220, size=n_stays),
        "diurnal_median_los": rng.normal(210, 25, size=n_stays),
    })
    uniq = pd.Series(df["subject_id"].unique()).sample(frac=1.0, random_state=seed).to_numpy()
    n_tr, n_va = int(len(uniq) * 0.70), int(len(uniq) * 0.15)
    df["split"] = df["subject_id"].map({s: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test")) for i, s in enumerate(uniq)})
    return df


def validate_cohort_invariants(df: pd.DataFrame) -> None:
    """Fail closed if post-discharge diagnosis columns or cross-split subject_id overlap exist."""
    bad = set(df.columns).intersection(FORBIDDEN_LEAKAGE_COLS)
    if bad:
        raise ValueError(f"COHORT LEAKAGE GUARD FAILED: forbidden columns present: {sorted(bad)}")
    if "subject_id" in df.columns and "split" in df.columns:
        tr = set(df.loc[df["split"] == "train", "subject_id"])
        va = set(df.loc[df["split"] == "val", "subject_id"])
        te = set(df.loc[df["split"] == "test", "subject_id"])
        if (tr & va) or (tr & te) or (va & te):
            raise ValueError("COHORT LEAKAGE GUARD FAILED: subject_id overlaps across train/val/test.")


def _full_03_dependencies_available() -> bool:
    for pkg in ("polars", "simpy", "lightgbm", "catboost", "xgboost", "lifelines"):
        try:
            importlib.import_module(pkg)
        except ImportError:
            return False
    return True


def _run_lite_stage_03(
    df: pd.DataFrame,
    out_dir: Path,
    decision_models: list[str],
    decision_mode: str,
    seed: int = 42,
) -> None:
    """
    Lightweight zero-extra-dependency Stage 03 fallback used only when optional
    ML packages (`lightgbm`, `catboost`, `simpy`, `polars`) are absent and
    `--allow-lite-fallback` is enabled. Runs AR(1), SARIMAX, all selected System-1
    decision models (`decision_adapters.py`), 2-Stage Tiered Cascade, Nested Hybrid
    Stack, and exact Romano et al. Split-CQR on the exact shared cohort.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Assign deterministic diurnal congestion deciles strictly from train quantiles
    diurnal_q = (
        df[df["split"] == "train"]
        .groupby(["arrival_dow", "arrival_hour"], as_index=False)["los_minutes"]
        .mean()
        .rename(columns={"los_minutes": "_diurnal_q_proxy"})
    )
    work = df.merge(diurnal_q, on=["arrival_dow", "arrival_hour"], how="left")
    work["queue_length_t0"] = np.clip((work["_diurnal_q_proxy"].fillna(200.0) - 120.0) / 18.0, 0.0, 35.0)
    work["lagged_wait_min"] = work["queue_length_t0"] * 4.2
    cong_score = (work["queue_length_t0"] + 1e-4 * work["lagged_wait_min"] + 1e-6 * work["_diurnal_q_proxy"].fillna(200.0)).to_numpy(dtype=float)
    tr_scores = cong_score[(work["split"] == "train").to_numpy()]
    cuts = np.quantile(tr_scores, np.linspace(0.1, 0.9, 9))
    if len(np.unique(cuts)) < 9:
        ranked = pd.Series(cong_score).rank(method="first").to_numpy(dtype=float)
        cuts = np.quantile(ranked[(work["split"] == "train").to_numpy()], np.linspace(0.1, 0.9, 9))
        work["congestion_decile"] = np.clip(np.searchsorted(cuts, ranked, side="right") + 1, 1, 10)
    else:
        work["congestion_decile"] = np.clip(np.searchsorted(cuts, cong_score, side="right") + 1, 1, 10)

    tr = work[work["split"] == "train"].reset_index(drop=True)
    va = work[work["split"] == "val"].reset_index(drop=True)
    te = work[work["split"] == "test"].reset_index(drop=True)

    val_pred = pd.DataFrame({"stay_id": va["stay_id"], "y_exceeds_4hr": va["exceeds_4hr"], "y_los_min": va["los_minutes"], "congestion_decile": va["congestion_decile"]})
    test_pred = pd.DataFrame({
        "stay_id": te["stay_id"], "y_exceeds_4hr": te["exceeds_4hr"], "y_requires_med": te["requires_ed_med"],
        "y_los_min": te["los_minutes"], "y_competing_dispo": te["competing_risk_dispo"],
        "congestion_decile": te["congestion_decile"], "acuity": te["acuity"],
        "gender": te["gender"], "arrival_transport": te["arrival_transport"], "has_missing_vitals": te["has_missing_vitals"],
    })
    meta_records: list[dict[str, Any]] = []
    native_rows: list[pd.DataFrame] = []

    # AR(1) & SARIMAX on hourly diurnal series
    hourly = tr.groupby(["arrival_dow", "arrival_hour"], as_index=False)["los_minutes"].mean().sort_values(["arrival_dow", "arrival_hour"])
    y_h = hourly["los_minutes"].to_numpy(dtype=float)
    for name, order in [("AR(1)", (1, 0, 0)), ("SARIMAX(1,0,1)(1,0,1,24)", (1, 0, 1))]:
        t0 = time.perf_counter()
        fit_r = SARIMAX(y_h, order=order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
        h_map = hourly.assign(_pred=np.clip(fit_r.fittedvalues, 20.0, 1440.0))[["arrival_dow", "arrival_hour", "_pred"]]
        tr_x = tr.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left")["_pred"].fillna(y_h.mean()).to_numpy().reshape(-1, 1)
        va_x = va.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left")["_pred"].fillna(y_h.mean()).to_numpy().reshape(-1, 1)
        te_x = te.merge(h_map, on=["arrival_dow", "arrival_hour"], how="left")["_pred"].fillna(y_h.mean()).to_numpy().reshape(-1, 1)
        clf = LogisticRegression().fit(tr_x, tr["exceeds_4hr"])
        val_pred[f"prob4__{name}"], val_pred[f"los__{name}"] = clf.predict_proba(va_x)[:, 1], va_x.ravel()
        test_pred[f"prob4__{name}"], test_pred[f"los__{name}"] = clf.predict_proba(te_x)[:, 1], te_x.ravel()
        meta_records.append({"model": name, "paradigm": "1_TimeSeries", "implementation_mode": "lite_native", "latency_ms_per_patient": round((time.perf_counter() - t0) * 1000.0 / max(len(te), 1), 4), "estimated_cost_usd_per_10k": 0.0, "est_vram_gb": 0.0, "on_prem_phi_safe": True, "license_type": "BSD-3-Clause"})

    # Multi-Architecture System-1 Decision Models via decision_adapters.py
    def _to_visits(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "stay_id": int(r.stay_id), "chiefcomplaint": str(r.chiefcomplaint or ""),
                "arrival_transport": str(r.arrival_transport or "UNKNOWN"),
                "acuity": int(r.acuity) if pd.notna(r.acuity) else None,
                "temperature_f": round(float(r.temperature_f), 1) if pd.notna(r.temperature_f) else None,
                "heartrate": round(float(r.heartrate), 1) if pd.notna(r.heartrate) else None,
                "o2sat": round(float(r.o2sat), 1) if pd.notna(r.o2sat) else None,
                "sbp": round(float(r.sbp), 1) if pd.notna(r.sbp) else None,
                "arrival_hour": int(r.arrival_hour), "arrival_dow": int(r.arrival_dow),
                "queue_length_t0": int(round(float(r.queue_length_t0))),
                "lagged_wait_min": round(float(r.lagged_wait_min), 1),
            }
            for r in frame.itertuples()
        ]

    va_visits, te_visits = _to_visits(va), _to_visits(te)
    cache = SQLiteDecisionCache(out_dir / "decision_cache.sqlite")
    sym_audits, adapters = [], {}
    try:
        for mid in decision_models:
            adapter = DecisionModelAdapter(model_id=mid, mode=decision_mode, cache=cache)
            adapters[mid] = adapter
            spec = adapter.spec
            va_out = [adapter.score_visit(v)["response"] for v in va_visits]
            te_out = [adapter.score_visit(v)["response"] for v in te_visits]
            p4_va = np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in va_out])
            p4_te = np.array([float(r["answers"]["exceeds_4hr_stay"]["value"]) for r in te_out])
            pmed_te = np.array([float(r["answers"]["requires_ed_medication"]["value"]) for r in te_out])
            if spec.supports_native_p10_p90:
                los_va = np.array([float(r["answers"]["los_minutes_estimate"]["number"]) for r in va_out])
                los_te = np.array([float(r["answers"]["los_minutes_estimate"]["number"]) for r in te_out])
                native_rows.append(pd.DataFrame({
                    "model": spec.display_name, "stay_id": te["stay_id"].to_numpy(),
                    "y_true_los": te["los_minutes"].to_numpy(dtype=float),
                    "congestion_decile": te["congestion_decile"].to_numpy(),
                    "p10": [float(r["answers"]["los_minutes_estimate"]["interval"][0]) for r in te_out],
                    "p90": [float(r["answers"]["los_minutes_estimate"]["interval"][1]) for r in te_out],
                }))
            else:
                los_va = np.array([float(r["answers"]["los_severity_band"]["implied_los_min"]) for r in va_out])
                los_te = np.array([float(r["answers"]["los_severity_band"]["implied_los_min"]) for r in te_out])
            dispo_te = np.array([[float(r["answers"]["disposition_pathway"]["probabilities"].get(c, 0.0)) for c in COMPETING_CLASSES] for r in te_out])
            cost_10k = float(np.mean([float(r.get("usage", {}).get("input_tokens", 220.0)) for r in te_out])) * 10_000.0 * (spec.cost_usd_per_1m_input_tokens / 1_000_000.0)
            sym = run_symmetry_and_batch_interference_audit(adapter, te_visits[: min(len(te_visits), 60)], n_repeats=3)
            sym_audits.append(sym)
            val_pred[f"prob4__{spec.display_name}"], val_pred[f"los__{spec.display_name}"] = p4_va, los_va
            test_pred[f"prob4__{spec.display_name}"], test_pred[f"los__{spec.display_name}"] = p4_te, los_te
            test_pred[f"probmed__{spec.display_name}"] = pmed_te
            test_pred[f"dispo__{spec.display_name}"] = np.array(COMPETING_CLASSES)[np.argmax(dispo_te, axis=1)]
            meta_records.append({
                "model": spec.display_name, "paradigm": "9_System1DecisionModels",
                "implementation_mode": "native" if adapter.effective_mode == "live" else "mock",
                "latency_ms_per_patient": spec.typical_latency_ms, "estimated_cost_usd_per_10k": round(cost_10k, 5),
                "est_vram_gb": spec.est_vram_gb, "on_prem_phi_safe": spec.on_prem_phi_safe, "license_type": spec.license_type,
            })

        s1_id = "verdict-1.4-151m" if "verdict-1.4-151m" in adapters else decision_models[-1]
        s2_id = "perplexity-decider-v1.3" if "perplexity-decider-v1.3" in adapters else decision_models[0]
        c_va = run_tiered_decision_cascade(adapters[s1_id], adapters[s2_id], va_visits, 0.25, 0.75)
        c_te = run_tiered_decision_cascade(adapters[s1_id], adapters[s2_id], te_visits, 0.25, 0.75)
        casc_summary = {k: v for k, v in c_te.items() if not isinstance(v, np.ndarray)}
        val_pred["prob4__Tiered_Cascade_Verdict_to_Decider"], val_pred["los__Tiered_Cascade_Verdict_to_Decider"] = c_va["prob_exceeds_4hr"], c_va["pred_los"]
        test_pred["prob4__Tiered_Cascade_Verdict_to_Decider"], test_pred["los__Tiered_Cascade_Verdict_to_Decider"] = c_te["prob_exceeds_4hr"], c_te["pred_los"]
        test_pred["probmed__Tiered_Cascade_Verdict_to_Decider"] = c_te["prob_requires_med"]
        test_pred["dispo__Tiered_Cascade_Verdict_to_Decider"] = np.array(COMPETING_CLASSES)[np.argmax(c_te["prob_dispo"], axis=1)]
        meta_records.append({"model": "Tiered_Cascade_Verdict_to_Decider", "paradigm": "9_System1Cascade", "implementation_mode": "mock", "latency_ms_per_patient": casc_summary["mean_expected_latency_ms"], "estimated_cost_usd_per_10k": casc_summary["estimated_cost_usd_per_10k"], "est_vram_gb": 28.0, "on_prem_phi_safe": True, "license_type": "Apache-2.0"})
    finally:
        cache.close()

    # Nested Hybrid Base vs. Full Hybrid Stack + Exact Split-CQR (Romano et al., NeurIPS 2019)
    half = max(10, len(va) // 2)
    idx_m, idx_c = np.arange(0, half), np.arange(half, len(va))
    sys1_col = "OpenJev_Qwen3_4B_Pointer" if "prob4__OpenJev_Qwen3_4B_Pointer" in val_pred.columns else f"{DECISION_MODEL_REGISTRY[decision_models[0]].display_name}"
    M_vb = np.column_stack([va["acuity"].fillna(3).to_numpy(), va["queue_length_t0"].to_numpy(), val_pred["los__AR(1)"].to_numpy()])
    M_tb = np.column_stack([te["acuity"].fillna(3).to_numpy(), te["queue_length_t0"].to_numpy(), test_pred["los__AR(1)"].to_numpy()])
    M_vf = np.column_stack([M_vb, val_pred[f"prob4__{sys1_col}"].to_numpy(), val_pred[f"los__{sys1_col}"].to_numpy()])
    M_tf = np.column_stack([M_tb, test_pred[f"prob4__{sys1_col}"].to_numpy(), test_pred[f"los__{sys1_col}"].to_numpy()])
    yb, yl = va["exceeds_4hr"].to_numpy(), va["los_minutes"].to_numpy(dtype=float)

    cb, rb = LogisticRegression().fit(M_vb[idx_m], yb[idx_m]), Ridge(alpha=5.0).fit(M_vb[idx_m], yl[idx_m])
    cf, rf = LogisticRegression().fit(M_vf[idx_m], yb[idx_m]), Ridge(alpha=5.0).fit(M_vf[idx_m], yl[idx_m])
    val_pred["prob4__Hybrid_NoSys1_Base"], val_pred["los__Hybrid_NoSys1_Base"] = cb.predict_proba(M_vb)[:, 1], np.clip(rb.predict(M_vb), 10.0, 2400.0)
    test_pred["prob4__Hybrid_NoSys1_Base"], test_pred["los__Hybrid_NoSys1_Base"] = cb.predict_proba(M_tb)[:, 1], np.clip(rb.predict(M_tb), 10.0, 2400.0)
    val_pred["prob4__Hybrid_Sys1_CQR_MDP"], val_pred["los__Hybrid_Sys1_CQR_MDP"] = cf.predict_proba(M_vf)[:, 1], np.clip(rf.predict(M_vf), 10.0, 2400.0)
    test_pred["prob4__Hybrid_Sys1_CQR_MDP"], test_pred["los__Hybrid_Sys1_CQR_MDP"] = cf.predict_proba(M_tf)[:, 1], np.clip(rf.predict(M_tf), 10.0, 2400.0)
    meta_records.extend([
        {"model": "Hybrid_NoSys1_Base", "paradigm": "10_HybridStack", "implementation_mode": "lite_native", "latency_ms_per_patient": 0.4, "estimated_cost_usd_per_10k": 0.0, "est_vram_gb": 0.0, "on_prem_phi_safe": True, "license_type": "Apache-2.0"},
        {"model": "Hybrid_Sys1_CQR_MDP", "paradigm": "10_HybridStack", "implementation_mode": "lite_native", "latency_ms_per_patient": 28.5, "estimated_cost_usd_per_10k": 0.0088, "est_vram_gb": 8.0, "on_prem_phi_safe": True, "license_type": "Apache-2.0"},
    ])

    q_lo = GradientBoostingRegressor(loss="quantile", alpha=0.05, n_estimators=100, max_depth=3, random_state=seed).fit(M_vf[idx_m], yl[idx_m])
    q_md = GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=100, max_depth=3, random_state=seed).fit(M_vf[idx_m], yl[idx_m])
    q_hi = GradientBoostingRegressor(loss="quantile", alpha=0.95, n_estimators=100, max_depth=3, random_state=seed).fit(M_vf[idx_m], yl[idx_m])
    cal_scores = np.maximum(q_lo.predict(M_vf[idx_c]) - yl[idx_c], yl[idx_c] - q_hi.predict(M_vf[idx_c]))
    q_hat = float(np.quantile(cal_scores, min(1.0, math.ceil((len(cal_scores) + 1) * 0.90) / max(len(cal_scores), 1)), method="higher"))
    lo_te = np.clip(q_lo.predict(M_tf) - q_hat, 0.0, None)
    hi_te = np.maximum(lo_te + 1.0, q_hi.predict(M_tf) + q_hat)
    cqr_df = pd.DataFrame({"stay_id": te["stay_id"].to_numpy(), "y_true_los": te["los_minutes"].to_numpy(dtype=float), "congestion_decile": te["congestion_decile"].to_numpy(), "cqr_median": q_md.predict(M_tf), "cqr_lower_90": lo_te, "cqr_upper_90": hi_te, "cqr_backend": "exact_split_CQR_lite"})

    _write_table(val_pred, out_dir, "val_predictions")
    _write_table(test_pred, out_dir, "test_predictions")
    _write_table(cqr_df, out_dir, "cqr_intervals")
    if native_rows:
        _write_table(pd.concat(native_rows, ignore_index=True), out_dir, "native_intervals")
    (out_dir / "model_metadata.json").write_text(json.dumps(meta_records, indent=2))
    (out_dir / "symmetry_and_batch_audit.json").write_text(json.dumps(sym_audits, indent=2))
    (out_dir / "cascade_summary.json").write_text(json.dumps(casc_summary, indent=2))
    (out_dir / "counterfactual_policy.json").write_text(json.dumps({"mode": "lite_fallback_no_simpy"}, indent=2))


def merge_benchmark_artifacts(trad_dir: Path, ml_dir: Path, merged_dir: Path) -> dict[str, Any]:
    """
    Strictly 1:1 `stay_id` merge of `02b_traditional_and_tsfm_baselines.py` and
    `03_models_benchmark.py` outputs for unified `04_evaluate_tripod_ai.py` ingestion.
    """
    merged_dir.mkdir(parents=True, exist_ok=True)

    val_ml = _read_table(ml_dir, "val_predictions")
    test_ml = _read_table(ml_dir, "test_predictions")
    val_trad = _read_table(trad_dir, "val_predictions_trad")
    test_trad = _read_table(trad_dir, "test_predictions_trad")

    trad_val_cols = ["stay_id"] + [c for c in val_trad.columns if c.startswith(("prob4__", "los__")) and c not in val_ml.columns]
    trad_test_cols = ["stay_id"] + [c for c in test_trad.columns if c.startswith(("prob4__", "los__")) and c not in test_ml.columns]

    val_merged = pd.merge(val_ml, val_trad[trad_val_cols], on="stay_id", how="inner", validate="one_to_one")
    test_merged = pd.merge(test_ml, test_trad[trad_test_cols], on="stay_id", how="inner", validate="one_to_one")

    if len(val_merged) != len(val_ml) or len(test_merged) != len(test_ml):
        raise ValueError(
            f"1:1 stay_id alignment failed! val: {len(val_merged)}/{len(val_ml)}, test: {len(test_merged)}/{len(test_ml)}"
        )

    _write_table(val_merged, merged_dir, "val_predictions")
    _write_table(test_merged, merged_dir, "test_predictions")

    # Merge model_metadata.json with Track A classical baselines from 02b
    ml_meta: list[dict[str, Any]] = json.loads((ml_dir / "model_metadata.json").read_text())
    existing_names = {m["model"] for m in ml_meta}
    trad_summary = json.loads((trad_dir / "traditional_baselines_summary.json").read_text())

    for entry in trad_summary.get("classical_clinical_and_biostat_track_a", []):
        m_name = entry["model"]
        if m_name not in existing_names:
            ml_meta.append({
                "model": m_name,
                "paradigm": f"0_{entry.get('family', 'Traditional')}",
                "implementation_mode": entry.get("mode", "native"),
                "latency_ms_per_patient": 0.05 if entry.get("family") == "ClinicalScore" else 0.25,
                "estimated_cost_usd_per_10k": 0.0,
                "est_vram_gb": 0.0,
                "on_prem_phi_safe": True,
                "license_type": "Open-Standard",
                "extra_metadata": {"source_stage": "02b_traditional_and_tsfm_baselines"},
            })
            existing_names.add(m_name)

    (merged_dir / "model_metadata.json").write_text(json.dumps(ml_meta, indent=2))
    (merged_dir / "traditional_track_b_summary.json").write_text(json.dumps(trad_summary, indent=2))

    # Carry forward interval tables and audit JSONs
    for stem in ("cqr_intervals", "native_intervals"):
        df_int = _read_table(ml_dir, stem, required=False)
        if not df_int.empty:
            _write_table(df_int, merged_dir, stem)
    for json_name in ("symmetry_and_batch_audit.json", "cascade_summary.json", "counterfactual_policy.json"):
        src = ml_dir / json_name
        if src.exists():
            shutil.copy2(src, merged_dir / json_name)

    n_models = len([c for c in test_merged.columns if c.startswith("prob4__")])
    return {
        "n_val_merged": len(val_merged),
        "n_test_merged": len(test_merged),
        "n_unified_track_a_models": n_models,
        "merged_dir": str(merged_dir),
    }


def _run_subprocess(cmd: list[str], stage_name: str) -> None:
    logger.info("Launching %s: %s", stage_name, " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"{stage_name} failed (exit {res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified ED Flow Benchmark Orchestrator (v3.2)")
    parser.add_argument("--features-parquet", type=str, default="", help="Optional shared MIMIC-IV-ED Parquet/CSV cohort")
    parser.add_argument("--output-dir", type=str, default="artifacts/unified_v32_run")
    parser.add_argument("--decision-mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--decision-models", type=str, default=",".join(DEFAULT_DECISION_MODELS))
    parser.add_argument("--n-stays-demo", type=int, default=1800)
    parser.add_argument("--n-beds", type=int, default=28)
    parser.add_argument("--n-sim-hours", type=int, default=480)
    parser.add_argument("--target-rho", type=float, default=0.82)
    parser.add_argument("--auto-calibrate-beds", action="store_true", help="Auto-calibrate Stage 2 SimPy beds from empirical LOS")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-lite-fallback", action="store_true", help="Allow lite Stage 03 if heavy ML packages are absent")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cohort_dir = out_root / "00_shared_cohort"
    trad_dir = out_root / "02b_traditional"
    ml_dir = out_root / "03_ml_sys1"
    merged_dir = out_root / "merged_predictions"
    report_dir = out_root / "tripod_report"
    cohort_dir.mkdir(parents=True, exist_ok=True)

    # Stage 0: Canonical Shared Cohort
    if args.features_parquet and Path(args.features_parquet).exists():
        fp = Path(args.features_parquet)
        cohort_df = pd.read_csv(fp) if fp.suffix.lower() == ".csv" else pd.read_parquet(fp)
        validate_cohort_invariants(cohort_df)
        shared_cohort_path = fp
    else:
        logger.info("Generating canonical patient-disjoint shared ED cohort (%d visits, seed=%d)...", args.n_stays_demo, args.seed)
        cohort_df = make_canonical_shared_cohort(n_stays=args.n_stays_demo, seed=args.seed)
        validate_cohort_invariants(cohort_df)
        shared_cohort_path = _write_table(cohort_df, cohort_dir, "shared_ed_cohort")

    # Stage 1: Traditional OR, Clinical Scores, Biostatistics & TSFM Baselines (02b)
    _run_subprocess(
        [
            sys.executable,
            str(_THIS_DIR / "02b_traditional_and_tsfm_baselines.py"),
            "--features-parquet", str(shared_cohort_path),
            "--output-dir", str(trad_dir),
            "--n-beds", str(args.n_beds),
            "--n-sim-hours", str(args.n_sim_hours),
            "--seed", str(args.seed),
        ],
        "Stage 1 (02b_traditional_and_tsfm_baselines)",
    )

    # Stage 2: 10-Paradigm + Multi-Architecture System-1 Suite (03)
    sel_models = [m.strip() for m in args.decision_models.split(",") if m.strip() in DECISION_MODEL_REGISTRY]
    stage3_mode = "full_03_models_benchmark"
    if _full_03_dependencies_available():
        _run_subprocess(
            [
                sys.executable,
                str(_THIS_DIR / "03_models_benchmark.py"),
                "--features-parquet", str(shared_cohort_path),
                "--output-dir", str(ml_dir),
                "--decision-mode", args.decision_mode,
                "--decision-models", ",".join(sel_models),
                "--n-beds", "0" if args.auto_calibrate_beds else str(args.n_beds),
                "--n-sim-hours", str(args.n_sim_hours),
                "--target-rho", str(args.target_rho),
                "--seed", str(args.seed),
            ],
            "Stage 2 (03_models_benchmark)",
        )
    elif args.allow_lite_fallback:
        stage3_mode = "lite_fallback_03"
        logger.warning("Optional heavy ML stack absent; running lite Stage 03 System-1 + Split-CQR fallback.")
        _run_lite_stage_03(cohort_df, ml_dir, sel_models, args.decision_mode, seed=args.seed)
    else:
        raise RuntimeError(
            "Full 03_models_benchmark.py dependencies (polars, simpy, lightgbm, catboost, xgboost, lifelines) "
            "not installed. Run `uv sync` or pass `--allow-lite-fallback`."
        )

    # Stage 3: Strict 1:1 stay_id Merge Layer
    merge_stats = merge_benchmark_artifacts(trad_dir, ml_dir, merged_dir)
    logger.info("Stage 3 merge complete: %s", merge_stats)

    # Stage 4: Unified TRIPOD+AI & Decision Index Evaluation (04)
    _run_subprocess(
        [
            sys.executable,
            str(_THIS_DIR / "04_evaluate_tripod_ai.py"),
            "--input-dir", str(merged_dir),
            "--report-dir", str(report_dir),
        ],
        "Stage 4 (04_evaluate_tripod_ai)",
    )

    # Stage 5: Export Antigravity Neon Master Prompt copy into run directory
    src_prompt = _THIS_DIR.parent / "prompts" / "ANTIGRAVITY_NEON_MASTER_PROMPT.md"
    if src_prompt.exists():
        shutil.copy2(src_prompt, out_root / "ANTIGRAVITY_NEON_MASTER_PROMPT.md")

    manifest = {
        "status": "ok",
        "seed": args.seed,
        "shared_cohort": str(shared_cohort_path),
        "stage2_execution_mode": stage3_mode,
        "merge_stats": merge_stats,
        "unified_leaderboard_csv": str(report_dir / "benchmark_summary.csv"),
        "unified_report_md": str(report_dir / "tripod_ai_report.md"),
        "figures": sorted(p.name for p in report_dir.glob("*.png")),
    }
    (out_root / "orchestrator_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Unified benchmark run complete. Manifest: %s", out_root / "orchestrator_manifest.json")


if __name__ == "__main__":
    main()
