"""
tests/test_leakage_and_models.py
--------------------------------
Comprehensive verification suite for `ed-flow-benchmark-orchestrator-v3`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.special import expit
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(module_name: str, candidates: list[Path]) -> ModuleType:
    for path in candidates:
        if path.exists():
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            spec = importlib.util.spec_from_file_location(module_name, path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            spec.loader.exec_module(mod)
            return mod
    pytest.skip(f"Module {module_name} not found")


def _call_mcp_tool(tool_obj: Any, *args: Any, **kwargs: Any) -> Any:
    if callable(tool_obj):
        return tool_obj(*args, **kwargs)
    if hasattr(tool_obj, "fn") and callable(tool_obj.fn):
        return tool_obj.fn(*args, **kwargs)
    raise TypeError(f"Unsupported FastMCP tool wrapper: {type(tool_obj)!r}")


@pytest.fixture(scope="module")
def adapters_mod() -> ModuleType:
    return _load_module("decision_adapters", [REPO_ROOT / "scripts" / "decision_adapters.py", REPO_ROOT / "src" / "ed_bench" / "decision_adapters.py"])


@pytest.fixture(scope="module")
def mcp_mod() -> ModuleType:
    return _load_module("ed_flow_bench_mcp", [REPO_ROOT / "scripts" / "ed_flow_bench_mcp.py", REPO_ROOT / "mcp_servers" / "ed_flow_bench_mcp.py"])


@pytest.fixture(scope="module")
def models_mod() -> ModuleType:
    return _load_module("ed_bench_03_models", [REPO_ROOT / "scripts" / "03_models_benchmark.py", REPO_ROOT / "src" / "ed_bench" / "03_models_benchmark.py"])


@pytest.fixture(scope="module")
def eval_mod() -> ModuleType:
    return _load_module("ed_bench_04_eval", [REPO_ROOT / "scripts" / "04_evaluate_tripod_ai.py", REPO_ROOT / "src" / "ed_bench" / "04_evaluate_tripod_ai.py"])


@pytest.fixture()
def mini_mimic_ed_dir(tmp_path: Path) -> Path:
    dispositions_all_8 = ["HOME", "ADMITTED", "TRANSFER", "LEFT WITHOUT BEING SEEN", "ELOPED", "LEFT AGAINST MEDICAL ADVICE", "EXPIRED", "OTHER"]
    edstays_rows, triage_rows, vitals_rows, pyxis_rows, medrecon_rows, diagnosis_rows = [], [], [], [], [], []
    stay_id = 1000
    for p_idx in range(20):
        subject_id, shifted_year = 50000 + p_idx, 2110 + (p_idx * 4) % 85
        for v_idx in range(2 if p_idx < 10 else 1):
            stay_id += 1
            intime = pd.Timestamp(f"{shifted_year}-03-{(p_idx % 25) + 1:02d} {(8 + v_idx * 5) % 24:02d}:00:00")
            outtime = intime - pd.Timedelta(minutes=10) if stay_id == 1030 else intime + pd.Timedelta(minutes=300 if stay_id % 2 == 0 else 120)
            dispo = dispositions_all_8[(stay_id - 1001) % len(dispositions_all_8)]
            edstays_rows.append({"subject_id": subject_id, "hadm_id": 90000 + stay_id if dispo == "ADMITTED" else np.nan, "stay_id": stay_id, "intime": intime.strftime("%Y-%m-%d %H:%M:%S"), "outtime": outtime.strftime("%Y-%m-%d %H:%M:%S"), "gender": "F" if p_idx % 2 == 0 else "M", "arrival_transport": "AMBULANCE" if stay_id % 3 == 0 else "WALK IN", "disposition": dispo})
            triage_rows.append({"subject_id": subject_id, "stay_id": stay_id, "temperature": 37.0 if stay_id == 1001 else (38.5 if stay_id == 1002 else (100.4 if stay_id == 1003 else 98.6)), "heartrate": 84.0, "resprate": 18.0, "o2sat": np.nan if stay_id == 1007 else 98.0, "sbp": 128.0, "dbp": 76.0, "pain": "unable" if stay_id == 1004 else ("critical" if stay_id == 1005 else "4"), "acuity": np.nan if stay_id == 1006 else ((stay_id - 1001) % 5) + 1, "chiefcomplaint": "Chest pain" if stay_id % 2 == 0 else "Ankle sprain"})
            vitals_rows.append({"subject_id": subject_id, "stay_id": stay_id, "charttime": (intime + pd.Timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S"), "temperature": 98.4, "heartrate": 82.0})
            medrecon_rows.append({"subject_id": subject_id, "stay_id": stay_id, "charttime": (intime + pd.Timedelta(minutes=20)).strftime("%Y-%m-%d %H:%M:%S"), "name": "Aspirin 81mg"})
            diagnosis_rows.append({"subject_id": subject_id, "stay_id": stay_id, "seq_num": 1, "icd_code": "R079", "icd_version": 10, "icd_title": "Chest pain, unspecified"})
    t_1001 = pd.Timestamp(edstays_rows[0]["intime"])
    pyxis_rows.extend([
        {"subject_id": 50000, "stay_id": 1001, "charttime": (t_1001 + pd.Timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M:%S"), "med_rn": 1, "gsn_rn": 1, "name": "Morphine"},
        {"subject_id": 50000, "stay_id": 1001, "charttime": (t_1001 + pd.Timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M:%S"), "med_rn": 1, "gsn_rn": 2, "name": "Morphine"},
        {"subject_id": 50000, "stay_id": 1001, "charttime": (t_1001 + pd.Timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M:%S"), "med_rn": 1, "gsn_rn": 3, "name": "Morphine"},
        {"subject_id": 50000, "stay_id": 1001, "charttime": (t_1001 + pd.Timedelta(minutes=70)).strftime("%Y-%m-%d %H:%M:%S"), "med_rn": 2, "gsn_rn": 1, "name": "Ondansetron"},
    ])
    pyxis_rows.append({"subject_id": 50000, "stay_id": 1002, "charttime": (pd.Timestamp(edstays_rows[1]["outtime"]) + pd.Timedelta(minutes=45)).strftime("%Y-%m-%d %H:%M:%S"), "med_rn": 1, "gsn_rn": 1, "name": "LatePostDischargeMed"})
    for name, rows in [("edstays", edstays_rows), ("triage", triage_rows), ("vitalsign", vitals_rows), ("pyxis", pyxis_rows), ("medrecon", medrecon_rows), ("diagnosis", diagnosis_rows)]:
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.csv", index=False)
    return tmp_path


def test_leakage_zero_subject_id_split_and_diagnosis_quarantine(mcp_mod: ModuleType, mini_mimic_ed_dir: Path, tmp_path: Path) -> None:
    audit = _call_mcp_tool(mcp_mod.audit_mimic_ed_leakage_and_schema, data_dir=str(mini_mimic_ed_dir))
    assert audit["data_quality_hazards"]["pyxis_extra_gsn_rows_requiring_dedup"] == 2
    assert audit["data_quality_hazards"]["triage_celsius_suspects"] == 2
    res = _call_mcp_tool(mcp_mod.build_meds_timeline_and_splits, data_dir=str(mini_mimic_ed_dir), output_dir=str(tmp_path / "out"), seed=42)
    assert res["train_test_patient_overlap"] == 0
    df = pl.read_parquet(res["output_parquet"])
    assert df.height == 29 and {"diagnosis", "icd_code", "icd_title"}.isdisjoint(set(df.columns))
    assert df.filter(pl.col("stay_id") == 1001)["temperature_f"][0] == pytest.approx(98.6, abs=1e-4)
    assert df.filter(pl.col("stay_id") == 1002)["temperature_f"][0] == pytest.approx(101.3, abs=1e-4)
    assert df.filter(pl.col("stay_id") == 1001)["time_to_first_med_min"][0] == 25
    assert df.filter(pl.col("stay_id") == 1002)["requires_ed_med"][0] == 0
    assert df.filter(pl.col("stay_id") == 1002)["time_to_first_med_min"][0] is None
    assert df.filter(pl.col("stay_id") == 1006)["has_missing_vitals"][0] == 1
    assert df.filter(pl.col("stay_id") == 1007)["has_missing_vitals"][0] == 1
    assert "output_meds_events_parquet" in res
    meds_df = pl.read_parquet(res["output_meds_events_parquet"])
    assert {"subject_id", "stay_id", "time", "code", "numeric_value", "text_value"}.issubset(set(meds_df.columns))
    assert {"ED_ARRIVAL", "ED_TRIAGE", "PYXIS_MED", "ED_DISPOSITION"}.issubset(set(meds_df["code"].unique().to_list()))


@pytest.mark.parametrize("forbidden_col", ["diagnosis", "icd_code", "outtime", "los_minutes", "exceeds_4hr", "disposition"])
def test_leakage_assert_no_leakage_blocks_forbidden_columns(models_mod: ModuleType, forbidden_col: str) -> None:
    df = models_mod.make_synthetic_mimic_demo(n_stays=120, seed=11)
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        models_mod.assert_no_leakage(df, models_mod.NUMERIC_FEATURES + [forbidden_col])


def test_decision_adapter_registry_cache_liquid_interval_and_mammoth_abstention(adapters_mod: ModuleType, tmp_path: Path) -> None:
    cache = adapters_mod.SQLiteDecisionCache(tmp_path / "cache.sqlite")
    try:
        v_comp = {"stay_id": 7001, "chiefcomplaint": "Chest pain", "arrival_transport": "AMBULANCE", "acuity": 2, "temperature_f": 99.1, "heartrate": 108.0, "o2sat": 96.0, "sbp": 118.0, "arrival_hour": 15, "arrival_dow": 2, "queue_length_t0": 8}
        liq = adapters_mod.DecisionModelAdapter("liquid-d1-2b", mode="mock", cache=cache)
        r1, r2 = liq.score_visit(v_comp), liq.score_visit(v_comp)
        assert r1["cache_hit"] is False and r2["cache_hit"] is True and cache.count() == 1
        los_est = r1["response"]["answers"]["los_minutes_estimate"]
        assert 15.0 <= los_est["interval"][0] < los_est["number"] < los_est["interval"][1] <= 1440.0

        v_miss = {"stay_id": 7002, "chiefcomplaint": "", "arrival_transport": "UNKNOWN", "acuity": None, "temperature_f": None, "heartrate": None, "o2sat": None, "sbp": None, "arrival_hour": 3, "arrival_dow": 6, "queue_length_t0": 0}
        rm = adapters_mod.DecisionModelAdapter("baseten-mammoth-27b", mode="mock", cache=cache).score_visit(v_miss)
        assert rm["routing_decision"] == "ABSTAIN_CLINICIAN_REVIEW" and rm["response"]["answers"]["disposition_pathway"]["abstained"] is True
    finally:
        cache.close()


def test_symmetry_batch_interference_and_tiered_cascade(adapters_mod: ModuleType) -> None:
    visits = [{"stay_id": 8000 + i, "chiefcomplaint": "Chest pain" if i % 2 == 0 else "Ankle sprain", "arrival_transport": "AMBULANCE" if i % 3 == 0 else "WALK IN", "acuity": (i % 5) + 1, "temperature_f": 98.6, "heartrate": 88.0, "o2sat": 98.0, "sbp": 124.0, "arrival_hour": i % 24, "arrival_dow": i % 7, "queue_length_t0": i % 10} for i in range(40)]
    sym_ptr = adapters_mod.run_symmetry_and_batch_interference_audit(adapters_mod.DecisionModelAdapter("openjev-qwen3-4b", mode="mock"), visits, n_repeats=3)
    assert sym_ptr["max_cross_question_batch_drift"] == pytest.approx(0.0, abs=1e-9) and sym_ptr["repeat_call_nondeterminism_rate"] == pytest.approx(0.0, abs=1e-9)
    sym_clef = adapters_mod.run_symmetry_and_batch_interference_audit(adapters_mod.DecisionModelAdapter("cloudflare-clef-flash", mode="mock"), visits, n_repeats=3)
    assert sym_clef["max_cross_question_batch_drift"] > 0.0
    s1, s2 = adapters_mod.DecisionModelAdapter("verdict-1.4-151m", mode="mock"), adapters_mod.DecisionModelAdapter("perplexity-decider-v1.3", mode="mock")
    casc = adapters_mod.run_tiered_decision_cascade(s1, s2, visits, 0.25, 0.75)
    assert 0.0 < casc["escalation_rate"] < 1.0 and casc["latency_savings_vs_stage2_pct"] > 0.0


def test_aa_decision_score_all_pass_fairness_and_stat_tests(eval_mod: ModuleType, models_mod: ModuleType) -> None:
    rng = np.random.default_rng(2026)
    x1, x2 = rng.normal(0, 1, size=1200), rng.normal(0, 1, size=1200)
    y = (rng.random(1200) < expit(0.5 * x1 + 1.4 * x2)).astype(int)
    p1, p2 = expit(0.5 * x1), expit(1.4 * x2)
    assert eval_mod.compute_aa_decision_score(y, p2) == pytest.approx(50.0 * (1.0 + accuracy_score(y, (p2 >= 0.5).astype(int)) - brier_score_loss(y, p2)), abs=1e-9)
    assert eval_mod.compute_all_pass_visit_consistency(np.array([1, 0, 1]), np.array([0.8, 0.2, 0.9]), np.array([1, 1, 0]), np.array([0.7, 0.4, 0.1]), np.array(["HOME", "ADMITTED", "HOME"]), np.array(["HOME", "ADMITTED", "HOME"])) == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert eval_mod.delong_roc_test_non_nested(y, p1, p2)["p_value"] < 0.01
    assert eval_mod.nested_lrt_and_wald_test(y, p1, p2)["lrt_p_value"] < 0.001
    demo = models_mod.make_synthetic_mimic_demo(n_stays=300, seed=9).rename(columns={"exceeds_4hr": "y_exceeds_4hr"})
    ft = eval_mod.compute_subgroup_fairness_table(demo, "TestModel", np.clip(0.8 - 0.15 * demo["acuity"].fillna(3), 0.05, 0.95).to_numpy())
    assert {"ESI_Acuity", "Sex", "Arrival_Transport", "Vitals_Completeness"}.issubset(set(ft["axis"].unique()))


def test_fastmcp_v3_inmemory_registry(mcp_mod: ModuleType) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    if hasattr(fastmcp, "Client"):
        async def _list() -> list[str]:
            async with fastmcp.Client(mcp_mod.mcp) as client:
                return [t.name for t in await client.list_tools()]
        assert {"audit_mimic_ed_leakage_and_schema", "build_meds_timeline_and_splits", "run_simpy_digital_twin", "score_decision_model", "score_jev_system_one", "run_symmetry_and_batch_audit", "run_tiered_cascade_eval", "solve_ctmc_absorbing_los", "evaluate_statistical_rigor"}.issubset(set(asyncio.run(_list())))


def test_track_b_digital_twin_bounded_queue_and_nondegenerate_sys1(models_mod: ModuleType, adapters_mod: ModuleType) -> None:
    df = models_mod.make_synthetic_mimic_demo(n_stays=900, seed=42)
    sim, hourly = models_mod.simulate_track_b_digital_twin(df[df["split"] == "train"], n_hours=720, n_ed_beds=32, n_fast_track_beds=0, seed=42)
    assert float(np.median(sim["queue_length_t0"])) < 100.0
    assert float(np.percentile(sim["queue_length_t0"], 90)) < 200.0
    attached = models_mod.attach_shadow_queue_state(df, hourly)
    te_visits = models_mod._df_to_visit_dicts(attached[attached["split"] == "test"])
    adapter = adapters_mod.DecisionModelAdapter("openjev-qwen3-4b", mode="mock")
    probs = np.array([float(adapter.score_visit(v)["response"]["answers"]["exceeds_4hr_stay"]["value"]) for v in te_visits])
    assert float(np.std(probs)) > 0.05


def test_nested_lrt_handles_constant_added_marker(eval_mod: ModuleType) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=200)
    y = (rng.random(200) < expit(0.8 * x)).astype(int)
    p_base = expit(0.8 * x)
    res = eval_mod.nested_lrt_and_wald_test(y, p_base, np.ones_like(p_base))
    assert res["lrt_chi2_df1"] == pytest.approx(0.0, abs=1e-9)
    assert res["lrt_p_value"] == pytest.approx(1.0, abs=1e-9)


def test_live_wire_protocol_schemas_and_response_normalization(adapters_mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    import json as _json

    for mid in ("baseten-elephant-9b", "laya-421m", "cloudflare-clef"):
        assert mid in adapters_mod.DECISION_MODEL_REGISTRY
    for lid in ("liquid-d1.2", "liquid-d1.2-ultra", "liquid-d1.3-ultra"):
        assert adapters_mod.DECISION_MODEL_REGISTRY[lid].default_base_url == "https://api.liquid.ai/decisions/v1/systemone"

    spec = adapters_mod.DECISION_MODEL_REGISTRY["openjev-qwen3-4b"]
    qs = adapters_mod.build_ed_questions(spec, negate_noul=True)
    assert "negated" not in qs["exceeds_4hr_stay"]
    assert "criteria" in qs["disposition_pathway"] and isinstance(qs["disposition_pathway"]["criteria"], dict)
    assert "options" not in qs["disposition_pathway"]
    assert "criteria" in qs["los_severity_band"] and isinstance(qs["los_severity_band"]["criteria"], list)
    assert "levels" not in qs["los_severity_band"]

    monkeypatch.setattr(adapters_mod, "_load_local_dotenv", lambda: None)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        adapters_mod.DecisionModelAdapter("jev-1.14.0", mode="live")

    local_adapter = adapters_mod.DecisionModelAdapter("openjev-qwen3-4b", mode="live", base_url="http://127.0.0.1:8001/v1/systemone")
    assert local_adapter.effective_mode == "live"

    captured_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = _json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        assert "state" in body and "input" not in body
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "answers": {
                    "exceeds_4hr_stay": {"type": "noul", "noul": 0.82},
                    "requires_ed_medication": {"type": "noul", "noul": 0.61},
                    "disposition_pathway": {
                        "type": "choice",
                        "choice": "ADMITTED",
                        "probabilities": {"HOME": 0.25, "ADMITTED": 0.65, "RENEGED": 0.05, "TRANSFER_EXPIRED": 0.05},
                    },
                    "los_severity_band": {"type": "score", "score": 2.1},
                },
            },
        )

    transport = httpx.MockTransport(_handler)
    v = {"stay_id": 9101, "chiefcomplaint": "Chest pain", "arrival_transport": "AMBULANCE", "acuity": 2, "temperature_f": 98.6, "heartrate": 96.0, "o2sat": 97.0, "sbp": 120.0, "arrival_hour": 12, "arrival_dow": 1, "queue_length_t0": 4}
    for mid in ("perplexity-decider-v1.3", "openjev-qwen3-4b"):
        adp = adapters_mod.DecisionModelAdapter(mid, mode="live", base_url="http://localhost:8009/v1/decisions", transport=transport)
        out = adp.score_visit(v)
        ans = out["response"]["answers"]
        assert ans["exceeds_4hr_stay"]["value"] == pytest.approx(0.82, abs=1e-6)
        assert ans["exceeds_4hr_stay"]["normalized_p_exceeds_4hr"] == pytest.approx(0.82, abs=1e-6)
        assert ans["disposition_pathway"]["value"] == "ADMITTED"
        assert ans["disposition_pathway"]["abstained"] is False
        assert ans["los_severity_band"]["implied_los_min"] > 300.0
    assert len(captured_payloads) == 2


def test_congestion_deciles_cover_1_to_10(models_mod: ModuleType) -> None:
    df = models_mod.make_synthetic_mimic_demo(n_stays=900, seed=42)
    _, hourly = models_mod.simulate_track_b_digital_twin(df[df["split"] == "train"], n_hours=720, n_ed_beds=32, n_fast_track_beds=0, seed=42)
    attached = models_mod.attach_shadow_queue_state(df, hourly)
    te_deciles = set(attached.loc[attached["split"] == "test", "congestion_decile"].astype(int).tolist())
    assert 10 in te_deciles and len(te_deciles) >= 8


def test_native_deephit_pm4py_and_d3rlpy_cql(models_mod: ModuleType) -> None:
    df = models_mod.make_synthetic_mimic_demo(n_stays=600, seed=42)
    sim, hourly = models_mod.simulate_track_b_digital_twin(df[df["split"] == "train"], n_hours=360, n_ed_beds=28, seed=42)
    df = models_mod.attach_shadow_queue_state(df, hourly)
    des_art = models_mod.fit_paradigm_4_des(df, sim)
    assert des_art.extra_metadata and "pm4py_log_fitness" in des_art.extra_metadata
    feat_cols = models_mod.NUMERIC_FEATURES + ["queue_length_t0", "lagged_wait_min"] + models_mod.CATEGORICAL_FEATURES
    surv_arts = models_mod.fit_paradigm_6_survival(df, feat_cols, seed=42)
    deephit = [a for a in surv_arts if a.name == "DeepHit_CompetingRisks"]
    assert len(deephit) == 1 and deephit[0].implementation_mode == "native"
    ope = models_mod.run_offline_rl_and_dr_ope(sim, seed=42)
    assert ope["rl_backend"] == "d3rlpy_DiscreteCQL_dr_ope"


def test_mcp_evaluate_statistical_rigor_hln_and_delong(mcp_mod: ModuleType) -> None:
    res = _call_mcp_tool(
        mcp_mod.evaluate_statistical_rigor,
        y_true_binary=[0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
        y_prob_model_a=[0.2, 0.7, 0.3, 0.65, 0.6, 0.4, 0.25, 0.7, 0.55, 0.3],
        y_prob_model_b=[0.1, 0.9, 0.2, 0.85, 0.8, 0.2, 0.15, 0.88, 0.75, 0.18],
        y_true_los=[100, 300, 150, 280, 320, 90, 110, 270, 290, 130],
        y_pred_los_a=[130, 240, 170, 230, 270, 120, 140, 230, 250, 150],
        y_pred_los_b=[105, 295, 145, 275, 315, 95, 115, 265, 285, 132],
    )
    assert "hln_modified_dm_mse_test" in res and "delong_roc_test" in res and "diebold_mariano_mse_test" in res
