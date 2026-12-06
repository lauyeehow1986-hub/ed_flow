"""FastMCP Server (v3) for Multi-Paradigm ED Patient Flow & System-1 Decision Benchmarking."""

from __future__ import annotations

import base64
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import simpy
from fastmcp import FastMCP
from pydantic import BaseModel, Field
from scipy.linalg import expm
from scipy.stats import norm, t as student_t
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
    DECISION_MODEL_REGISTRY,
    DecisionModelAdapter,
    SQLiteDecisionCache,
    list_registered_decision_models,
    run_symmetry_and_batch_interference_audit,
    run_tiered_decision_cascade,
)

mcp = FastMCP(
    name="ed-flow-benchmark-mcp-v3",
    instructions=(
        "Audits MIMIC-IV-ED / MC-MED schemas for clinical and temporal leakage, "
        "runs calibrated SimPy digital-twin queue replay, scores 13 open-weight & "
        "proprietary System-1 decision models with SHA-256 caching, runs AA-Symmetry & "
        "batch interference audits, simulates tiered edge-to-cloud cascades, and computes "
        "TRIPOD+AI & AA Decision Score metrics."
    ),
)


class EDVisitState(BaseModel):
    stay_id: int
    chiefcomplaint: str = ""
    arrival_transport: str = "UNKNOWN"
    acuity: int | None = None
    temperature_f: float | None = None
    heartrate: float | None = None
    resprate: float | None = None
    o2sat: float | None = None
    sbp: float | None = None
    dbp: float | None = None
    pain_numeric: float | None = None
    arrival_hour: int = Field(ge=0, le=23)
    arrival_dow: int = Field(ge=0, le=6)
    queue_length_t0: int | None = None
    lagged_wait_min: float | None = None


@mcp.tool()
def audit_mimic_ed_leakage_and_schema(data_dir: str) -> dict[str, Any]:
    """Audit MIMIC-IV-ED CSV/Parquet files for leakage, date-shifting, and cleaning traps."""
    root = Path(data_dir)
    required = ["edstays", "triage", "vitalsign", "pyxis", "medrecon", "diagnosis"]
    found = {}
    for tbl in required:
        for ext in (".csv.gz", ".csv", ".parquet"):
            candidate = root / f"{tbl}{ext}"
            if candidate.exists():
                found[tbl] = str(candidate)
                break
    missing = [t for t in required if t not in found]
    if missing:
        return {"status": "error", "missing_tables": missing, "found": found}

    con = duckdb.connect(database=":memory:")
    for tbl, path in found.items():
        reader = "read_parquet" if path.endswith(".parquet") else "read_csv_auto"
        con.execute(f"CREATE VIEW {tbl} AS SELECT * FROM {reader}('{path}')")

    ed_stats = con.execute("""
        SELECT COUNT(*), COUNT(DISTINCT subject_id), MIN(EXTRACT(YEAR FROM intime)), MAX(EXTRACT(YEAR FROM intime)),
               SUM(CASE WHEN outtime <= intime THEN 1 ELSE 0 END),
               SUM(CASE WHEN disposition NOT IN ('HOME', 'ADMITTED') THEN 1 ELSE 0 END)
        FROM edstays
    """).fetchone()
    triage_stats = con.execute("""
        SELECT SUM(CASE WHEN TRY_CAST(temperature AS DOUBLE) < 45 THEN 1 ELSE 0 END),
               SUM(CASE WHEN acuity IS NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN pain IS NOT NULL AND TRY_CAST(pain AS DOUBLE) IS NULL THEN 1 ELSE 0 END)
        FROM triage
    """).fetchone()
    pyxis_dup = con.execute("SELECT COUNT(*) - COUNT(DISTINCT (stay_id, med_rn)) FROM pyxis").fetchone()[0]
    dispo_breakdown = dict(con.execute("SELECT COALESCE(disposition, 'NULL'), COUNT(*) FROM edstays GROUP BY 1").fetchall())
    year_span = (ed_stats[3] - ed_stats[2]) if (ed_stats[2] and ed_stats[3]) else 0
    return {
        "status": "ok",
        "counts": {"n_stays": ed_stats[0], "n_patients": ed_stats[1], "repeat_visit_ratio": round(ed_stats[0] / max(ed_stats[1], 1), 3), "non_positive_los_rows": ed_stats[4], "non_binary_dispositions": ed_stats[5]},
        "disposition_breakdown": dispo_breakdown,
        "data_quality_hazards": {"triage_celsius_suspects": triage_stats[0], "triage_missing_acuity": triage_stats[1], "triage_freetext_pain": triage_stats[2], "pyxis_extra_gsn_rows_requiring_dedup": pyxis_dup},
        "leakage_and_design_warnings": [
            f"DATE_SHIFT_DETECTED: intime spans {ed_stats[2]}-{ed_stats[3]} ({year_span} yrs). Use Track B SimPy DES.",
            "DIAGNOSIS_LEAKAGE_GUARD: Quarantine `diagnosis` table (billed post-discharge).",
            "NO_TRIAGE_TIMESTAMP: Use `edstays.intime + INTERVAL 1 SECOND` per MIMICEL convention.",
            "PATIENT_SPLIT_GUARD: Split disjointly on `subject_id` to prevent repeat-visitor leakage.",
        ],
    }


@mcp.tool()
def build_meds_timeline_and_splits(data_dir: str, output_dir: str, train_frac: float = 0.70, val_frac: float = 0.15, seed: int = 42) -> dict[str, Any]:
    """Build leak-free, patient-disjoint feature table & MEDS-style event log in Parquet."""
    root, out = Path(data_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    for t in ("edstays", "triage", "pyxis"):
        p = next((root / f"{t}{ext}" for ext in (".parquet", ".csv.gz", ".csv") if (root / f"{t}{ext}").exists()), None)
        if p is None:
            raise FileNotFoundError(f"Table {t} not found in {data_dir}")
        fn = "read_parquet" if p.suffix == ".parquet" else "read_csv_auto"
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM {fn}('{p}')")

    df = con.sql("""
        WITH first_med AS (
            SELECT p.stay_id, MIN(p.charttime) AS first_pyxis_time, COUNT(DISTINCT p.med_rn) AS n_med_dispensations
            FROM pyxis p
            INNER JOIN edstays e ON p.stay_id = e.stay_id
            WHERE p.charttime BETWEEN e.intime AND e.outtime
            GROUP BY p.stay_id
        )
        SELECT e.subject_id, e.stay_id, e.hadm_id, e.intime, e.outtime,
               DATE_DIFF('minute', e.intime, e.outtime) AS los_minutes,
               EXTRACT(HOUR FROM e.intime) AS arrival_hour, EXTRACT(DOW FROM e.intime) AS arrival_dow, EXTRACT(MONTH FROM e.intime) AS arrival_month,
               e.gender, e.arrival_transport, e.disposition,
               CASE WHEN e.disposition = 'HOME' THEN 'HOME' WHEN e.disposition = 'ADMITTED' THEN 'ADMITTED'
                    WHEN e.disposition IN ('LEFT WITHOUT BEING SEEN', 'ELOPED', 'LEFT AGAINST MEDICAL ADVICE') THEN 'RENEGED' ELSE 'TRANSFER_EXPIRED' END AS competing_risk_dispo,
               CASE WHEN DATE_DIFF('minute', e.intime, e.outtime) > 240 THEN 1 ELSE 0 END AS exceeds_4hr,
               CASE WHEN m.first_pyxis_time IS NOT NULL THEN 1 ELSE 0 END AS requires_ed_med,
               DATE_DIFF('minute', e.intime, m.first_pyxis_time) AS time_to_first_med_min,
               CASE WHEN TRY_CAST(t.temperature AS DOUBLE) < 45 THEN TRY_CAST(t.temperature AS DOUBLE) * 9.0/5.0 + 32.0 ELSE TRY_CAST(t.temperature AS DOUBLE) END AS temperature_f,
               TRY_CAST(t.heartrate AS DOUBLE) AS heartrate, TRY_CAST(t.resprate AS DOUBLE) AS resprate,
               TRY_CAST(t.o2sat AS DOUBLE) AS o2sat, TRY_CAST(t.sbp AS DOUBLE) AS sbp, TRY_CAST(t.dbp AS DOUBLE) AS dbp,
               TRY_CAST(t.pain AS DOUBLE) AS pain_numeric, t.acuity,
               CASE WHEN t.acuity IS NULL OR TRY_CAST(t.temperature AS DOUBLE) IS NULL OR TRY_CAST(t.heartrate AS DOUBLE) IS NULL
                         OR TRY_CAST(t.resprate AS DOUBLE) IS NULL OR TRY_CAST(t.o2sat AS DOUBLE) IS NULL
                         OR TRY_CAST(t.sbp AS DOUBLE) IS NULL OR TRY_CAST(t.dbp AS DOUBLE) IS NULL THEN 1 ELSE 0 END AS has_missing_vitals,
               COALESCE(t.chiefcomplaint, '') AS chiefcomplaint
        FROM edstays e LEFT JOIN triage t ON e.stay_id = t.stay_id LEFT JOIN first_med m ON e.stay_id = m.stay_id
        WHERE e.intime IS NOT NULL AND e.outtime IS NOT NULL AND e.outtime > e.intime
    """).pl()

    patients = df.select("subject_id").unique().sample(fraction=1.0, shuffle=True, seed=seed)
    n_tr, n_va = int(patients.height * train_frac), int(patients.height * val_frac)
    split_map = patients.with_row_index("idx").with_columns(
        pl.when(pl.col("idx") < n_tr).then(pl.lit("train")).when(pl.col("idx") < n_tr + n_va).then(pl.lit("val")).otherwise(pl.lit("test")).alias("split")
    ).select(["subject_id", "split"])
    df = df.join(split_map, on="subject_id", how="left")
    diurnal = df.filter(pl.col("split") == "train").group_by(["arrival_dow", "arrival_hour"]).agg(pl.len().alias("diurnal_volume"), pl.col("los_minutes").median().alias("diurnal_median_los"))
    df = df.join(diurnal, on=["arrival_dow", "arrival_hour"], how="left")
    out_path = out / "mimic_ed_benchmark_features.parquet"
    df.write_parquet(out_path)

    meds_df = con.sql("""
        WITH valid_stays AS (
            SELECT subject_id, stay_id, intime, outtime,
                   CASE WHEN disposition = 'HOME' THEN 'HOME' WHEN disposition = 'ADMITTED' THEN 'ADMITTED'
                        WHEN disposition IN ('LEFT WITHOUT BEING SEEN', 'ELOPED', 'LEFT AGAINST MEDICAL ADVICE') THEN 'RENEGED' ELSE 'TRANSFER_EXPIRED' END AS competing_risk_dispo
            FROM edstays
            WHERE intime IS NOT NULL AND outtime IS NOT NULL AND outtime > intime
        ),
        dedup_pyxis AS (
            SELECT p.subject_id, p.stay_id, p.med_rn, MIN(p.charttime) AS charttime, ANY_VALUE(p.name) AS med_name
            FROM pyxis p
            INNER JOIN valid_stays e ON p.stay_id = e.stay_id
            WHERE p.charttime BETWEEN e.intime AND e.outtime
            GROUP BY p.subject_id, p.stay_id, p.med_rn
        )
        SELECT subject_id, stay_id, intime AS time, 'ED_ARRIVAL' AS code, CAST(NULL AS DOUBLE) AS numeric_value, arrival_transport AS text_value
        FROM edstays WHERE intime IS NOT NULL AND outtime IS NOT NULL AND outtime > intime
        UNION ALL
        SELECT e.subject_id, e.stay_id, e.intime + INTERVAL 1 SECOND AS time, 'ED_TRIAGE' AS code, TRY_CAST(t.acuity AS DOUBLE) AS numeric_value, COALESCE(t.chiefcomplaint, '') AS text_value
        FROM valid_stays e LEFT JOIN triage t ON e.stay_id = t.stay_id
        UNION ALL
        SELECT subject_id, stay_id, charttime AS time, 'PYXIS_MED' AS code, CAST(med_rn AS DOUBLE) AS numeric_value, COALESCE(CAST(med_name AS VARCHAR), '') AS text_value
        FROM dedup_pyxis
        UNION ALL
        SELECT subject_id, stay_id, outtime AS time, 'ED_DISPOSITION' AS code, DATE_DIFF('minute', intime, outtime) AS numeric_value, competing_risk_dispo AS text_value
        FROM valid_stays
        ORDER BY subject_id, stay_id, time
    """).pl()
    meds_path = out / "meds_events.parquet"
    meds_df.write_parquet(meds_path)

    overlap = set(df.filter(pl.col("split") == "train")["subject_id"].to_list()) & set(df.filter(pl.col("split") == "test")["subject_id"].to_list())
    return {"status": "ok", "output_parquet": str(out_path), "output_meds_events_parquet": str(meds_path), "rows": df.height, "meds_event_rows": meds_df.height, "split_counts": df.group_by("split").len().to_dicts(), "train_test_patient_overlap": len(overlap)}


@mcp.tool()
def run_simpy_digital_twin(n_hours: int = 720, n_ed_beds: int = 32, n_fast_track_beds: int = 0, base_arrivals_per_hour: float = 11.5, surge_multiplier: float = 1.8, seed: int = 42) -> dict[str, Any]:
    """Run Track B multiclass priority ED Discrete-Event Simulation with LWBS reneging."""
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    main_beds = simpy.PriorityResource(env, capacity=n_ed_beds)
    fast_track = simpy.PriorityResource(env, capacity=n_fast_track_beds) if n_fast_track_beds > 0 else None
    records: list[dict[str, Any]] = []

    def patient_flow(pid: int, acuity: int, arrival_t: float) -> Any:
        res = fast_track if (fast_track is not None and acuity >= 4) else main_beds
        patience = float(rng.lognormal(mean=4.6, sigma=0.6)) if acuity >= 4 else 1e6
        with res.request(priority=acuity) as req:
            outcome = yield req | env.timeout(patience)
            wait_min = env.now - arrival_t
            if req not in outcome:
                records.append({"pid": pid, "wait_min": wait_min, "los_min": wait_min, "disposition": "RENEGED"})
                return
            yield env.timeout(float(rng.lognormal(mean={1: 5.4, 2: 5.1, 3: 4.8, 4: 4.1, 5: 3.7}[acuity], sigma=0.55)))
            los_min = env.now - arrival_t
            records.append({"pid": pid, "wait_min": wait_min, "los_min": los_min, "disposition": "ADMITTED" if rng.random() < {1: 0.78, 2: 0.56, 3: 0.34, 4: 0.08, 5: 0.02}[acuity] else "HOME"})

    def arrival_generator() -> Any:
        pid = 0
        while env.now < n_hours * 60:
            hod = (env.now / 60.0) % 24.0
            rate = (base_arrivals_per_hour * (1.0 + 0.45 * math.sin(2 * math.pi * (hod - 9.0) / 24.0)) * (surge_multiplier if (int(env.now // 60) % 72) in (14, 15, 16, 17) else 1.0)) / 60.0
            yield env.timeout(float(rng.exponential(1.0 / max(rate, 1e-4))))
            pid += 1
            env.process(patient_flow(pid, int(rng.choice([1, 2, 3, 4, 5], p=[0.04, 0.24, 0.48, 0.20, 0.04])), env.now))

    env.process(arrival_generator())
    env.run(until=n_hours * 60)
    los, waits = np.array([r["los_min"] for r in records]), np.array([r["wait_min"] for r in records])
    return {"status": "ok", "n_simulated_visits": len(records), "mean_wait_min": round(float(waits.mean()), 2), "p90_wait_min": round(float(np.percentile(waits, 90)), 2), "mean_los_min": round(float(los.mean()), 2), "exceeds_4hr_rate": round(float(np.mean(los > 240.0)), 4), "lwbs_reneging_rate": round(float(np.mean([r["disposition"] == "RENEGED" for r in records])), 4)}


@mcp.tool()
def score_decision_model(visit: dict[str, Any], model_id: str = "openjev-qwen3-4b", mode: Literal["live", "mock"] = "mock", cache_db: str = "") -> dict[str, Any]:
    """Score an ED visit using any registered System-1 decision model with optional SHA-256 caching."""
    state = EDVisitState(**visit).model_dump()
    cache = SQLiteDecisionCache(cache_db) if cache_db else None
    try:
        res = DecisionModelAdapter(model_id=model_id, mode=mode, cache=cache).score_visit(state)
        res["available_models"] = sorted(DECISION_MODEL_REGISTRY.keys())
        return res
    finally:
        if cache is not None:
            cache.close()


@mcp.tool()
def score_jev_system_one(visit: dict[str, Any], mode: Literal["live", "mock"] = "mock", model: str = "jev-1.14.0") -> dict[str, Any]:
    """Backward-compatible Jev 1.14 scoring wrapper backed by DecisionModelAdapter."""
    res = score_decision_model(visit=visit, model_id=model if model in DECISION_MODEL_REGISTRY else "jev-1.14.0", mode=mode)
    res["request_schema_used"] = "POST /v1/systemone (batched Noul+Choice+Score)"
    return res


@mcp.tool()
def run_symmetry_and_batch_audit(visits: list[dict[str, Any]], model_ids: list[str] | None = None, mode: Literal["live", "mock"] = "mock") -> dict[str, Any]:
    """Audit AA-Symmetry invariance, repeat non-determinism, and cross-question batch interference."""
    validated = [EDVisitState(**v).model_dump() for v in visits]
    targets = model_ids or ["jev-1.14.0", "openjev-qwen3-4b", "liquid-d1.2-ultra", "perplexity-decider-v1.3", "baseten-mammoth-27b", "cloudflare-clef-flash"]
    return {"status": "ok", "n_models_audited": len(targets), "audits": [run_symmetry_and_batch_interference_audit(DecisionModelAdapter(mid, mode=mode), validated, n_repeats=3) for mid in targets]}


@mcp.tool()
def run_tiered_cascade_eval(visits: list[dict[str, Any]], stage1_model_id: str = "verdict-1.4-151m", stage2_model_id: str = "perplexity-decider-v1.3", low_threshold: float = 0.25, high_threshold: float = 0.75, mode: Literal["live", "mock"] = "mock") -> dict[str, Any]:
    """Evaluate a 2-stage edge-to-frontier System-1 decision cascade on latency, cost, and escalation."""
    validated = [EDVisitState(**v).model_dump() for v in visits]
    out = run_tiered_decision_cascade(DecisionModelAdapter(stage1_model_id, mode=mode), DecisionModelAdapter(stage2_model_id, mode=mode), validated, low_threshold, high_threshold)
    return {"status": "ok", **{k: v for k, v in out.items() if not isinstance(v, np.ndarray)}, "registry_size": len(list_registered_decision_models())}


@mcp.tool()
def solve_ctmc_absorbing_los(generator_q: list[list[float]], horizon_minutes: float = 240.0) -> dict[str, Any]:
    """Compute exact CTMC transition matrix exp(Q*t) and mean absorption times (-Q_T^-1 * 1)."""
    q = np.array(generator_q, dtype=float)
    transient_idx = [i for i in range(q.shape[0]) if q[i, i] < -1e-12]
    expected_los = (-np.linalg.inv(q[np.ix_(transient_idx, transient_idx)]) @ np.ones(len(transient_idx))).tolist()
    return {"status": "ok", "horizon_minutes": horizon_minutes, "transition_matrix_at_horizon": np.round(expm(q * horizon_minutes), 5).tolist(), "expected_time_to_absorption_min": [round(x, 2) for x in expected_los]}


@mcp.tool()
def evaluate_statistical_rigor(y_true_binary: list[int], y_prob_model_a: list[float], y_prob_model_b: list[float], y_true_los: list[float], y_pred_los_a: list[float], y_pred_los_b: list[float], n_bins: int = 15) -> dict[str, Any]:
    """Compute AUROC, PR-AUC, Brier, ECE, AA Decision Score, MAE, RMSE, Net Benefit & DM test."""
    yt, pa, pb = np.asarray(y_true_binary), np.asarray(y_prob_model_a), np.asarray(y_prob_model_b)
    yl, la, lb = np.asarray(y_true_los), np.asarray(y_pred_los_a), np.asarray(y_pred_los_b)

    def _ece(y: np.ndarray, p: np.ndarray) -> float:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        return float(sum((m.sum() / len(y)) * abs(y[m].mean() - p[m].mean()) for lo, hi in zip(bins[:-1], bins[1:]) for m in [(p >= lo) & (p < hi if hi < 1.0 else p <= hi)] if m.any()))

    def _nb(y: np.ndarray, p: np.ndarray, pt: float) -> float:
        pred = p >= pt
        return float((np.sum(pred & (y == 1)) / len(y)) - (np.sum(pred & (y == 0)) / len(y)) * (pt / (1.0 - pt)))

    n = len(yl)
    d = (yl - la) ** 2 - (yl - lb) ** 2
    d_mean = float(d.mean())
    var_d = float(np.var(d, ddof=1)) if n > 1 else 0.0
    dm_stat = float(d_mean / (math.sqrt(max(var_d, 1e-12) / max(n, 1))))
    dm_hln = float(dm_stat * math.sqrt((n - 1.0) / max(n, 1))) if n > 1 else dm_stat
    hln_p = float(2.0 * student_t.sf(abs(dm_hln), df=max(n - 1, 1)))

    def _midrank(x: np.ndarray) -> np.ndarray:
        j = np.argsort(x)
        z = x[j]
        tr = np.empty(len(x), dtype=float)
        i = 0
        while i < len(x):
            k = i
            while k < len(x) and z[k] == z[i]:
                k += 1
            tr[i:k] = 0.5 * (i + k - 1) + 1.0
            i = k
        out_r = np.empty(len(x), dtype=float)
        out_r[j] = tr
        return out_r

    order = np.argsort(-yt)
    m_pos, n_neg = int(yt.sum()), len(yt) - int(yt.sum())
    if m_pos >= 2 and n_neg >= 2:
        preds = np.vstack([pa[order], pb[order]])
        tx, ty, tz = np.empty((2, m_pos)), np.empty((2, n_neg)), np.empty((2, m_pos + n_neg))
        for r in range(2):
            tx[r], ty[r], tz[r] = _midrank(preds[r, :m_pos]), _midrank(preds[r, m_pos:]), _midrank(preds[r, :])
        aucs = tz[:, :m_pos].sum(axis=1) / (m_pos * n_neg) - (m_pos + 1.0) / (2.0 * n_neg)
        cov = np.cov((tz[:, :m_pos] - tx) / n_neg) / m_pos + np.cov(1.0 - (tz[:, m_pos:] - ty) / m_pos) / n_neg
        diff_auc = float(aucs[1] - aucs[0])
        z_delong = diff_auc / math.sqrt(max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-15))
        delong_res = {"auc_a": round(float(aucs[0]), 4), "auc_b": round(float(aucs[1]), 4), "diff_b_minus_a": round(diff_auc, 4), "z_stat": round(z_delong, 4), "p_value": round(float(2.0 * norm.sf(abs(z_delong))), 6)}
    else:
        delong_res = {"auc_a": None, "auc_b": None, "diff_b_minus_a": None, "z_stat": None, "p_value": None}

    def _sum(p: np.ndarray, lh: np.ndarray) -> dict[str, float]:
        acc, brier = float(accuracy_score(yt, (p >= 0.5).astype(int))), float(brier_score_loss(yt, p))
        return {"auroc": round(float(roc_auc_score(yt, p)), 4), "pr_auc": round(float(average_precision_score(yt, p)), 4), "brier": round(brier, 4), "ece_15bin": round(_ece(yt, p), 4), "aa_decision_score": round(50.0 * (1.0 + acc - brier), 2), "mae_min": round(float(mean_absolute_error(yl, lh)), 2), "rmse_min": round(float(root_mean_squared_error(yl, lh)), 2), "net_benefit_pt_0.30": round(_nb(yt, p, 0.30), 4), "net_benefit_pt_0.50": round(_nb(yt, p, 0.50), 4)}

    return {
        "status": "ok",
        "model_a": _sum(pa, la),
        "model_b": _sum(pb, lb),
        "delong_roc_test": delong_res,
        "hln_modified_dm_mse_test": {"dm_hln_stat": round(dm_hln, 4), "df": max(n - 1, 1), "p_value": round(hln_p, 6)},
        "diebold_mariano_mse_test": {"dm_stat": round(dm_stat, 4), "p_value": round(float(2.0 * (1.0 - norm.cdf(abs(dm_stat)))), 6)},
    }


# ---------------------------------------------------------------------------
# SEP-1865 Antigravity MCP App: Real-Time Benchmark Reviewer & Triage Sandbox
# ---------------------------------------------------------------------------
APP_URI = "ui://ed-flow/dashboard.html"
PANE_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "ED Flow Benchmark"},
            {"type": "global", "title": "ED Flow Benchmark"},
        ]
    },
}
APP_ONLY_META: dict[str, Any] = {"ui": {"visibility": ["app"]}}


def _resolve_workspace_root() -> Path:
    candidates = [
        Path(os.environ["ED_FLOW_ROOT"]) if os.environ.get("ED_FLOW_ROOT") else None,
        Path(__file__).resolve().parents[1],
        Path.cwd(),
    ]
    for cand in candidates:
        if cand is not None and (cand / "artifacts").exists():
            return cand
    return Path.cwd()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _available_run_ids(root: Path) -> list[str]:
    art = root / "artifacts"
    preferred = [
        "nhamcs_2022_calibrated_run",
        "nhamcs_2022_run",
        "mimic_demo_v22_run",
        "unified_v32_run",
    ]
    runs = [r for r in preferred if (art / r / "tripod_report" / "benchmark_summary.csv").exists()]
    if art.exists():
        for p in sorted(art.iterdir()):
            if p.is_dir() and p.name not in runs and (p / "tripod_report" / "benchmark_summary.csv").exists():
                runs.append(p.name)
    return runs


def _build_run_payload(run_id: str = "nhamcs_2022_calibrated_run") -> dict[str, Any]:
    root = _resolve_workspace_root()
    avail = _available_run_ids(root)
    active = run_id if run_id in avail else (avail[0] if avail else run_id)
    run_dir = root / "artifacts" / active
    report_dir = run_dir / "tripod_report"

    lb_df = pd.read_csv(report_dir / "benchmark_summary.csv") if (report_dir / "benchmark_summary.csv").exists() else pd.DataFrame()
    int_df = pd.read_csv(report_dir / "interval_comparison.csv") if (report_dir / "interval_comparison.csv").exists() else pd.DataFrame()
    fair_df = pd.read_csv(report_dir / "subgroup_fairness.csv") if (report_dir / "subgroup_fairness.csv").exists() else pd.DataFrame()

    metrics_json = json.loads((report_dir / "tripod_ai_metrics.json").read_text(encoding="utf-8")) if (report_dir / "tripod_ai_metrics.json").exists() else {}
    cf_path = run_dir / "03_ml_sys1" / "counterfactual_policy.json"
    counterfactual = json.loads(cf_path.read_text(encoding="utf-8")) if cf_path.exists() else metrics_json.get("counterfactual_policy_and_ope", {})

    manifest_path = run_dir / "orchestrator_manifest.json"
    dataset_label = active
    if manifest_path.exists():
        dataset_label = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("shared_cohort", active))

    prev = 0.0
    if not fair_df.empty and {"subgroup", "prevalence_gt4h", "n"}.issubset(fair_df.columns):
        sex_sub = fair_df[fair_df["axis"] == "Sex"] if "axis" in fair_df.columns else pd.DataFrame()
        if not sex_sub.empty:
            tot_n = float(sex_sub["n"].sum())
            if tot_n > 0:
                prev = float((sex_sub["prevalence_gt4h"] * sex_sub["n"]).sum() / tot_n)

    wt_path = root / "artifacts" / "nhamcs_2022_calibrated_run" / "waittime_benchmark.json"
    waittime = json.loads(wt_path.read_text(encoding="utf-8")) if wt_path.exists() else None

    ol_path = root / "artifacts" / "live_ollama_ed_eval" / "live_ollama_summary.json"
    live_ollama = json.loads(ol_path.read_text(encoding="utf-8")) if ol_path.exists() else None

    return _sanitize_json({
        "status": "ok",
        "available_runs": avail,
        "active_run": active,
        "cohort_summary": {
            "n_test": int(metrics_json.get("n_test", 0)),
            "n_val": int(metrics_json.get("n_val", 0)),
            "prevalence_gt4hr": round(prev, 4),
            "dataset_label": dataset_label,
        },
        "leaderboard": lb_df.to_dict(orient="records"),
        "interval_comparison": int_df.to_dict(orient="records"),
        "counterfactual": counterfactual,
        "statistical_tests": metrics_json.get("statistical_hypothesis_tests", {}),
        "track_b_summary": metrics_json.get("traditional_track_b_summary", {}),
        "subgroup_fairness": fair_df.head(30).to_dict(orient="records"),
        "waittime": waittime,
        "live_ollama": live_ollama,
    })


@mcp.resource(APP_URI, name="ED Flow Benchmark Reviewer App", mime_type="text/html;profile=mcp-app", meta={"ui": {"prefersBorder": False}})
def ed_flow_dashboard_html() -> str:
    """Serve the self-contained SEP-1865 interactive MCP App HTML."""
    override = os.environ.get("ED_FLOW_APP_HTML", "")
    candidates = [
        Path(override) if override else None,
        _resolve_workspace_root() / "mcp_app" / "dist" / "ed_flow_mcp_app.html",
        Path(__file__).resolve().parents[1] / "mcp_app" / "dist" / "ed_flow_mcp_app.html",
    ]
    for p in candidates:
        if p is not None and p.exists():
            return p.read_text(encoding="utf-8")
    raise FileNotFoundError("Compiled MCP App HTML not found at mcp_app/dist/ed_flow_mcp_app.html")


@mcp.tool(title="Open ED Flow Benchmark Reviewer", meta=PANE_META)
def open_ed_benchmark_reviewer(run_id: str = "nhamcs_2022_calibrated_run") -> dict[str, Any]:
    """Open the interactive ED Flow Benchmark MCP App with optional run_id selection."""
    return _build_run_payload(run_id)


@mcp.tool(meta=APP_ONLY_META)
def app_load_benchmark_run(run_id: str = "nhamcs_2022_calibrated_run") -> dict[str, Any]:
    """App-only real-time loader switching between calibrated NHAMCS, uncalibrated NHAMCS, and MIMIC Demo runs."""
    return _build_run_payload(run_id)


@mcp.tool(meta=APP_ONLY_META)
def app_get_diagnostic_plots(run_id: str = "nhamcs_2022_calibrated_run") -> dict[str, Any]:
    """App-only loader returning the 4 TRIPOD+AI PNG diagnostic figures as data URIs."""
    root = _resolve_workspace_root()
    report_dir = root / "artifacts" / run_id / "tripod_report"
    plot_specs = [
        ("calibration_curves.png", "Calibration Curves (Pre vs. Post Temperature Scaling)"),
        ("error_by_congestion_decile.png", "LOS MAE Across Congestion Deciles (Quiet D1 -> Surge D10)"),
        ("decision_curves.png", "Clinical Net Benefit Decision Curves"),
        ("pareto_latency_vs_decision_score.png", "Pareto Frontier: Latency vs. AA Decision Score"),
    ]
    plots = []
    for fname, title in plot_specs:
        fpath = report_dir / fname
        if fpath.exists():
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            plots.append({"filename": fname, "title": title, "data_uri": f"data:image/png;base64,{b64}"})
    return {"status": "ok", "run_id": run_id, "plots": plots}


@mcp.tool(meta=APP_ONLY_META)
def app_score_live_patient(
    visit: dict[str, Any],
    model_id: str = "ollama-medgemma-4b",
    mode: Literal["live", "mock"] = "mock",
) -> dict[str, Any]:
    """App-only live patient triage scorer supporting local Ollama MedGemma/SLMJev and System-1 models."""
    merged = {
        "stay_id": int(visit.get("stay_id", 99_999)),
        "chiefcomplaint": str(visit.get("chiefcomplaint", "")),
        "arrival_transport": str(visit.get("arrival_transport", "WALK IN")),
        "acuity": visit.get("acuity", 3),
        "temperature_f": visit.get("temperature_f", 98.6),
        "heartrate": visit.get("heartrate", 84.0),
        "resprate": visit.get("resprate", 18.0),
        "o2sat": visit.get("o2sat", 98.0),
        "sbp": visit.get("sbp", 122.0),
        "dbp": visit.get("dbp", 76.0),
        "pain_numeric": visit.get("pain_numeric", 4.0),
        "arrival_hour": int(visit.get("arrival_hour", 14)),
        "arrival_dow": int(visit.get("arrival_dow", 2)),
        "queue_length_t0": visit.get("queue_length_t0", 4),
        "lagged_wait_min": visit.get("lagged_wait_min", 16.0),
    }
    state = EDVisitState(**merged).model_dump()
    cache = SQLiteDecisionCache(_resolve_workspace_root() / "artifacts" / "live_ollama_ed_eval" / "live_ollama_cache.sqlite")
    try:
        res = DecisionModelAdapter(model_id=model_id, mode=mode, cache=cache).score_visit(state)
    finally:
        cache.close()
    ans = res["response"]["answers"]
    p4 = float(ans["exceeds_4hr_stay"].get("normalized_p_exceeds_4hr", ans["exceeds_4hr_stay"]["value"]))
    pmed = float(ans["requires_ed_medication"]["value"])
    dispo_probs = ans["disposition_pathway"]["probabilities"]
    top_dispo = str(ans["disposition_pathway"]["choice"])
    los_est = float(
        ans["los_minutes_estimate"]["number"]
        if "los_minutes_estimate" in ans
        else ans["los_severity_band"]["implied_los_min"]
    )
    return _sanitize_json({
        "status": "ok",
        "model_id": model_id,
        "mode": res["mode"],
        "cache_hit": res["cache_hit"],
        "latency_ms": res["latency_ms"],
        "routing_decision": res["routing_decision"],
        "p_exceeds_4hr": round(p4, 4),
        "p_requires_med": round(pmed, 4),
        "disposition_probabilities": dispo_probs,
        "top_disposition": top_dispo,
        "los_estimate_min": round(los_est, 1),
    })


@mcp.tool(meta=APP_ONLY_META)
def app_run_live_simpy_whatif(
    run_id: str = "nhamcs_2022_calibrated_run",
    n_ed_beds: int = 51,
    n_fast_track_beds: int = 4,
    surge_multiplier: float = 1.6,
    seed: int = 42,
) -> dict[str, Any]:
    """App-only live 168-hour SimPy capacity simulator backed by the real train cohort LOS distribution."""
    root = _resolve_workspace_root()
    pq_map = {
        "nhamcs_2022_calibrated_run": root / "data" / "processed" / "nhamcs_2022_ed" / "nhamcs_2022_benchmark_features.parquet",
        "nhamcs_2022_run": root / "data" / "processed" / "nhamcs_2022_ed" / "nhamcs_2022_benchmark_features.parquet",
        "mimic_demo_v22_run": root / "data" / "processed" / "mimic_demo_v22" / "mimic_ed_benchmark_features.parquet",
    }
    pq = pq_map.get(run_id, root / "data" / "processed" / "mimic_ed_benchmark_features.parquet")
    pool: list[tuple[int, float]] = []
    if pq.exists():
        df = pd.read_parquet(pq, columns=["split", "acuity", "los_minutes"])
        tr = df[df["split"] == "train"]
        for r in tr.iloc[: min(len(tr), 2500)].itertuples():
            ac = int(np.clip(int(r.acuity) if pd.notna(r.acuity) else 3, 1, 5))
            los_v = float(np.clip(float(r.los_minutes), 20.0, 1440.0)) if pd.notna(r.los_minutes) else 180.0
            pool.append((ac, los_v))

    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    main_res = simpy.PriorityResource(env, capacity=max(4, n_ed_beds - n_fast_track_beds))
    ft_res = simpy.PriorityResource(env, capacity=n_fast_track_beds) if n_fast_track_beds > 0 else None
    logs: list[dict[str, Any]] = []
    n_hours = 168

    def _visit(arr_t: float, ac: int, emp_los: float) -> Any:
        res = ft_res if (ft_res is not None and ac >= 4) else main_res
        patience = float(rng.lognormal(mean=4.5, sigma=0.6)) if ac >= 4 else 1e6
        with res.request(priority=ac) as req:
            ev = yield req | env.timeout(patience)
            wait = float(env.now - arr_t)
            if req not in ev:
                logs.append({"hour": int(arr_t // 60), "wait": wait, "los": wait, "reneged": 1})
                return
            svc = max(20.0, emp_los * float(rng.uniform(0.55, 0.80)))
            yield env.timeout(svc)
            logs.append({"hour": int(arr_t // 60), "wait": wait, "los": wait + svc, "reneged": 0})

    def _arr() -> Any:
        while env.now < n_hours * 60:
            hod = (env.now / 60.0) % 24.0
            is_surge = (int(env.now // 60) % 72) in (13, 14, 15, 16, 17)
            lam = (11.5 * (1.0 + 0.45 * math.sin(2.0 * math.pi * (hod - 9.0) / 24.0)) * (surge_multiplier if is_surge else 1.0)) / 60.0
            yield env.timeout(float(rng.exponential(1.0 / max(lam, 1e-4))))
            if pool:
                ac, el = pool[int(rng.integers(0, len(pool)))]
            else:
                ac, el = int(rng.choice([1, 2, 3, 4, 5], p=[0.04, 0.24, 0.48, 0.20, 0.04])), float(rng.lognormal(5.3, 0.45))
            env.process(_visit(env.now, ac, el))

    env.process(_arr())
    env.run(until=n_hours * 60)
    vdf = pd.DataFrame(logs)
    hourly = vdf.groupby("hour", as_index=False).agg(mean_wait_min=("wait", "mean")).sort_values("hour")
    return _sanitize_json({
        "status": "ok",
        "run_id": run_id,
        "n_visits": int(len(vdf)),
        "mean_wait_min": round(float(vdf["wait"].mean()), 2),
        "p90_wait_min": round(float(np.percentile(vdf["wait"], 90)), 2),
        "lwbs_rate": round(float(vdf["reneged"].mean()), 4),
        "exceeds_4hr_rate": round(float((vdf["los"] > 240.0).mean()), 4),
        "hourly_series": [{"hour": int(r.hour), "mean_wait_min": round(float(r.mean_wait_min), 1)} for r in hourly.itertuples()],
    })


if __name__ == "__main__":
    mcp.run()
