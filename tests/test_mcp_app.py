"""
tests/test_mcp_app.py
---------------------
TDD verification for the SEP-1865 Antigravity MCP App (`ed-flow-benchmark-v3`):
1. `ui://ed-flow/dashboard.html` resource (text/html;profile=mcp-app, <10 MiB, CSP-safe).
2. `open_ed_benchmark_reviewer` tool metadata (`aux_pane` + `global` entrypoints, `{}` default).
3. Four `visibility=["app"]` real-time backend tools (`app_load_benchmark_run`,
   `app_get_diagnostic_plots`, `app_score_live_patient`, `app_run_live_simpy_whatif`).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import fastmcp
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mcp_mod() -> ModuleType:
    path = REPO_ROOT / "scripts" / "ed_flow_bench_mcp.py"
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("ed_flow_bench_mcp_app_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ed_flow_bench_mcp_app_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mcp_app_resource_and_entrypoint_metadata() -> None:
    mcp_mod = _load_mcp_mod()

    async def _run() -> None:
        async with fastmcp.Client(mcp_mod.mcp) as client:
            tools = await client.list_tools()
            by_name = {t.name: t for t in tools}
            assert "open_ed_benchmark_reviewer" in by_name
            reviewer = by_name["open_ed_benchmark_reviewer"]
            assert reviewer.meta is not None
            assert reviewer.meta["ui"]["resourceUri"] == "ui://ed-flow/dashboard.html"
            entrypoints = reviewer.meta["com.google.antigravity/ui"]["entrypoints"]
            ep_types = {ep["type"]: ep["title"] for ep in entrypoints}
            assert ep_types == {"aux_pane": "ED Flow Benchmark", "global": "ED Flow Benchmark"}

            resources = await client.list_resources()
            res_map = {str(r.uri): r for r in resources}
            assert "ui://ed-flow/dashboard.html" in res_map
            res_meta = res_map["ui://ed-flow/dashboard.html"]
            mime = getattr(res_meta, "mime_type", None) or getattr(res_meta, "mimeType", None)
            assert mime == "text/html;profile=mcp-app"
            assert res_meta.meta is not None and res_meta.meta["ui"]["prefersBorder"] is False

            contents = await client.read_resource("ui://ed-flow/dashboard.html")
            html = contents[0].text
            assert 5_000 < len(html.encode("utf-8")) < 10 * 1024 * 1024
            assert "<script src=\"http" not in html.lower()
            assert "ui/initialize" in html or "ext-apps" in html

            # Calling with empty `{}` (entrypoint launch contract) must succeed and stay < 900 KiB
            call_res = await client.call_tool("open_ed_benchmark_reviewer", {})
            sc: dict[str, Any] = call_res.structured_content
            assert len(json.dumps(sc).encode("utf-8")) < 900_000
            assert "nhamcs_2022_calibrated_run" in sc["available_runs"]
            assert sc["active_run"] == "nhamcs_2022_calibrated_run"
            assert len(sc["leaderboard"]) >= 30
            assert "waittime" in sc and "live_ollama" in sc

    asyncio.run(_run())


def test_mcp_app_only_realtime_tools() -> None:
    mcp_mod = _load_mcp_mod()

    async def _run() -> None:
        async with fastmcp.Client(mcp_mod.mcp) as client:
            tools = await client.list_tools()
            by_name = {t.name: t for t in tools}
            app_tools = [
                "app_load_benchmark_run",
                "app_get_diagnostic_plots",
                "app_score_live_patient",
                "app_run_live_simpy_whatif",
            ]
            for tname in app_tools:
                assert tname in by_name, f"Missing app-only tool {tname}"
                assert by_name[tname].meta["ui"]["visibility"] == ["app"]

            loaded = (await client.call_tool("app_load_benchmark_run", {"run_id": "nhamcs_2022_calibrated_run"})).structured_content
            assert len(loaded["leaderboard"]) >= 30
            assert loaded["counterfactual"]["calibrated_n_ed_beds"] == 51

            plots = (await client.call_tool("app_get_diagnostic_plots", {"run_id": "nhamcs_2022_calibrated_run"})).structured_content
            assert len(plots["plots"]) == 4
            for item in plots["plots"]:
                assert item["data_uri"].startswith("data:image/png;base64,")

            scored = (
                await client.call_tool(
                    "app_score_live_patient",
                    {
                        "visit": {
                            "chiefcomplaint": "Chest pain",
                            "arrival_transport": "AMBULANCE",
                            "acuity": 2,
                            "temperature_f": 98.9,
                            "heartrate": 112.0,
                            "resprate": 22.0,
                            "o2sat": 94.0,
                            "sbp": 106.0,
                            "dbp": 68.0,
                            "pain_numeric": 8.0,
                            "arrival_hour": 15,
                            "arrival_dow": 2,
                            "queue_length_t0": 6,
                        },
                        "model_id": "openjev-qwen3-4b",
                        "mode": "mock",
                    },
                )
            ).structured_content
            assert 0.0 <= scored["p_exceeds_4hr"] <= 1.0
            assert 0.0 <= scored["p_requires_med"] <= 1.0
            assert sum(scored["disposition_probabilities"].values()) == pytest.approx(1.0, abs=1e-2)
            assert scored["los_estimate_min"] >= 15.0
            assert scored["routing_decision"]

            sim = (
                await client.call_tool(
                    "app_run_live_simpy_whatif",
                    {
                        "run_id": "nhamcs_2022_calibrated_run",
                        "n_ed_beds": 51,
                        "n_fast_track_beds": 4,
                        "surge_multiplier": 1.6,
                    },
                )
            ).structured_content
            assert sim["mean_wait_min"] >= 0.0
            assert sim["p90_wait_min"] >= sim["mean_wait_min"]
            assert 0.0 <= sim["lwbs_rate"] <= 1.0
            assert len(sim["hourly_series"]) >= 24

    asyncio.run(_run())
