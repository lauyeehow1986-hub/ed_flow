"""
tests/test_capacity_and_ollama_live.py
--------------------------------------
TDD verification for:
1. Empirical service-time capacity calibration (`calibrate_ed_bed_capacity`)
   preventing supercritical queue blow-up in `simulate_track_b_digital_twin`.
2. First-class live local Ollama System-1 adapter (`protocol="ollama_local"`),
   including prompt polarity/option order, JSON parsing, and SHA-256 SQLite caching.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path) -> ModuleType:
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_calibrate_ed_bed_capacity_prevents_nhamcs_queue_blowup() -> None:
    models_mod = _load_module("ed_bench_03_models_cal", REPO_ROOT / "scripts" / "03_models_benchmark.py")
    assert hasattr(models_mod, "calibrate_ed_bed_capacity"), "calibrate_ed_bed_capacity helper must exist"

    rng = np.random.default_rng(42)
    n = 400
    # Heavy-tailed NHAMCS-like real LOS distribution (~220 min median, long tail up to 4800 min)
    los = np.clip(rng.lognormal(mean=5.40, sigma=0.72, size=n), 20.0, 4800.0)
    pool = pd.DataFrame(
        {
            "acuity": rng.choice([1, 2, 3, 4, 5], size=n, p=[0.02, 0.16, 0.52, 0.25, 0.05]),
            "los_minutes": los,
            "competing_risk_dispo": rng.choice(["HOME", "ADMITTED", "RENEGED"], size=n, p=[0.80, 0.15, 0.05]),
        }
    )

    cal_beds = models_mod.calibrate_ed_bed_capacity(pool, base_arrivals_per_hour=11.5, target_rho=0.82)
    assert isinstance(cal_beds, int)
    assert 32 < cal_beds <= 90, f"Expected calibrated beds in (32, 90], got {cal_beds}"

    visits, hourly = models_mod.simulate_track_b_digital_twin(
        pool, n_hours=168, n_ed_beds=cal_beds, n_fast_track_beds=0, base_arrivals_per_hour=11.5, seed=42
    )
    assert not visits.empty and not hourly.empty
    assert float(visits["wait_min"].mean()) < 150.0
    assert int(visits["queue_length_t0"].max()) < 150


def test_ollama_local_adapter_protocol_symmetry_and_cache(tmp_path: Path) -> None:
    adapters_mod = _load_module("decision_adapters_ollama", REPO_ROOT / "scripts" / "decision_adapters.py")

    for mid in ("ollama-slmjev-1.7b", "ollama-medgemma-4b", "ollama-qwen25-1.5b"):
        assert mid in adapters_mod.DECISION_MODEL_REGISTRY
        spec = adapters_mod.DECISION_MODEL_REGISTRY[mid]
        assert spec.protocol == "ollama_local"
        assert spec.on_prem_phi_safe is True

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        assert payload["model"] == "slmjev-judge-p5:latest"
        assert payload["stream"] is False
        assert payload["format"] == "json"
        assert payload["think"] is False
        assert payload["options"]["temperature"] == 0

        user_prompt = payload["messages"][-1]["content"]
        # Respond dynamically based on which questions are present in prompt
        if "only_single" in user_prompt or "requires_ed_medication" not in user_prompt:
            ans = {"exceeds_4hr_stay": {"value": 0.28}}
        else:
            ans = {
                "exceeds_4hr_stay": {"value": 0.72},
                "requires_ed_medication": {"value": 0.85},
                "disposition_pathway": {"choice": "ADMITTED", "probabilities": {"HOME": 0.18, "ADMITTED": 0.76, "RENEGED": 0.03, "TRANSFER_EXPIRED": 0.03}},
                "los_severity_band": {"score": 2},
            }
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(ans)}})

    cache = adapters_mod.SQLiteDecisionCache(tmp_path / "ollama_cache.sqlite")
    try:
        adapter = adapters_mod.DecisionModelAdapter(
            model_id="ollama-slmjev-1.7b",
            mode="live",
            cache=cache,
            transport=httpx.MockTransport(handler),
        )
        assert adapter.effective_mode == "live"
        state = {
            "stay_id": 9001,
            "chiefcomplaint": "Chest pain",
            "arrival_transport": "AMBULANCE",
            "acuity": 2,
            "heartrate": 108.0,
            "sbp": 114.0,
            "arrival_hour": 14,
            "arrival_dow": 2,
        }

        res1 = adapter.score_visit(state)
        assert len(captured_payloads) == 1
        assert res1["mode"] == "live"
        ans1 = res1["response"]["answers"]
        assert ans1["exceeds_4hr_stay"]["value"] == pytest.approx(0.72, abs=1e-4)
        assert ans1["requires_ed_medication"]["value"] == pytest.approx(0.85, abs=1e-4)
        assert ans1["disposition_pathway"]["choice"] == "ADMITTED"
        assert ans1["los_severity_band"]["implied_los_min"] == pytest.approx(360.0, abs=1e-2)

        # Second identical call hits SHA-256 SQLite cache
        res2 = adapter.score_visit(state)
        assert res2["cache_hit"] is True
        assert len(captured_payloads) == 1

        # Negation polarity & option reversal check
        q_neg = adapters_mod.build_ed_questions(adapter.spec, negate_noul=True, reverse_choice_options=True)
        res_neg = adapter.score_visit(state, questions=q_neg)
        assert len(captured_payloads) == 2
        prompt_neg = captured_payloads[1]["messages"][-1]["content"]
        assert "240 minutes or less" in prompt_neg
        # Reversed choice list should put TRANSFER_EXPIRED before HOME
        assert prompt_neg.index("TRANSFER_EXPIRED") < prompt_neg.index("HOME")

        # Single-question isolation check
        q_single = adapters_mod.build_ed_questions(adapter.spec, only_question="exceeds_4hr_stay")
        res_single = adapter.score_visit(state, questions=q_single)
        assert len(captured_payloads) == 3
        prompt_single = captured_payloads[2]["messages"][-1]["content"]
        assert "requires_ed_medication" not in prompt_single
        assert res_single["response"]["answers"]["exceeds_4hr_stay"]["value"] == pytest.approx(0.28, abs=1e-4)
    finally:
        cache.close()
