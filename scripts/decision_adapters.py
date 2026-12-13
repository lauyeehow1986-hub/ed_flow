"""
decision_adapters.py
--------------------
Pluggable Multi-Architecture System-1 Decision Model Adapter Registry for
`ed-flow-benchmark-orchestrator-v3`.
"""

from __future__ import annotations

import hashlib
import json
import math
import gc
import os
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal


def _load_local_dotenv() -> None:
    """Silently load key=value pairs from repo .env and ~/.env without overwriting existing env vars."""
    candidates = [Path(__file__).resolve().parent.parent / ".env", Path.home() / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            text = env_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val

import numpy as np

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

COMPETING_CLASSES = ["HOME", "ADMITTED", "RENEGED", "TRANSFER_EXPIRED"]
COMPETING_CLASSES_WITH_ABSTAIN = COMPETING_CLASSES + ["ABSTAIN_INSUFFICIENT_DATA"]
DISPO_CRITERIA: dict[str, str] = {
    "HOME": "Discharged home safely after ED evaluation.",
    "ADMITTED": "Admitted to an inpatient hospital bed from the ED.",
    "RENEGED": "Left without being seen (LWBS), eloped, or left against medical advice.",
    "TRANSFER_EXPIRED": "Transferred to an external facility, expired in ED, or other disposition.",
    "ABSTAIN_INSUFFICIENT_DATA": "Insufficient triage or vital sign data; escalate to clinician review.",
}


@dataclass(frozen=True)
class DecisionModelSpec:
    model_id: str
    display_name: str
    protocol: Literal["systemone", "openai_decisions", "liquid_d1", "local_hf", "local_cpu", "ollama_local"]
    mechanism: str
    license_type: str
    on_prem_phi_safe: bool
    default_base_url: str
    api_key_env: str
    upstream_model_name: str
    cost_usd_per_1m_input_tokens: float
    est_vram_gb: float
    typical_latency_ms: float
    supports_native_p10_p90: bool = False
    supports_explicit_abstention: bool = False
    supports_multimodal: bool = False
    mock_ece_scale: float = 1.0
    mock_flip_sensitivity: float = 0.01
    mock_batch_coupling: float = 0.005
    mock_repeat_jitter: float = 0.0


DECISION_MODEL_REGISTRY: dict[str, DecisionModelSpec] = {
    "jev-1.14.0": DecisionModelSpec(
        model_id="jev-1.14.0", display_name="Jev_1.14_SystemOne", protocol="systemone",
        mechanism="proprietary_system1", license_type="Proprietary Hosted", on_prem_phi_safe=False,
        default_base_url="https://api.typesafe.ai/v1/systemone", api_key_env="TYPESAFE_API_KEY",
        upstream_model_name="jev-1.14.0", cost_usd_per_1m_input_tokens=0.042, est_vram_gb=0.0,
        typical_latency_ms=145.0, supports_multimodal=True, mock_ece_scale=1.18,
        mock_flip_sensitivity=0.035, mock_batch_coupling=0.008, mock_repeat_jitter=0.012,
    ),
    "openjev-diffusiongemma-26b": DecisionModelSpec(
        model_id="openjev-diffusiongemma-26b", display_name="OpenJev_DiffusionGemma_26B", protocol="systemone",
        mechanism="discrete_diffusion_canvas", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OPENJEV_BASE_URL", "http://localhost:8000/v1/systemone"),
        api_key_env="OPENJEV_API_KEY", upstream_model_name="diffusiongemma-26b-a4b",
        cost_usd_per_1m_input_tokens=0.008, est_vram_gb=24.0, typical_latency_ms=94.0,
        supports_multimodal=True, mock_ece_scale=1.08, mock_flip_sensitivity=0.018,
        mock_batch_coupling=0.014, mock_repeat_jitter=0.004,
    ),
    "openjev-qwen3-4b": DecisionModelSpec(
        model_id="openjev-qwen3-4b", display_name="OpenJev_Qwen3_4B_Pointer", protocol="systemone",
        mechanism="pointer_head_order_invariant", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OPENJEV_POINTER_URL", "http://localhost:8001/v1/systemone"),
        api_key_env="OPENJEV_API_KEY", upstream_model_name="wev-ai/openjev-qwen3-4b",
        cost_usd_per_1m_input_tokens=0.004, est_vram_gb=8.0, typical_latency_ms=28.0,
        mock_ece_scale=1.02, mock_flip_sensitivity=0.004, mock_batch_coupling=0.0, mock_repeat_jitter=0.0,
    ),
    "liquid-d1.2": DecisionModelSpec(
        model_id="liquid-d1.2", display_name="Liquid_d1_2", protocol="liquid_d1",
        mechanism="lfm_omnimodal_decision", license_type="Proprietary Hosted", on_prem_phi_safe=False,
        default_base_url="https://api.liquid.ai/decisions/v1/systemone", api_key_env="LIQUID_API_KEY",
        upstream_model_name="d1.2", cost_usd_per_1m_input_tokens=0.020, est_vram_gb=0.0,
        typical_latency_ms=95.0, supports_native_p10_p90=True, supports_explicit_abstention=True,
        supports_multimodal=True, mock_ece_scale=1.03, mock_flip_sensitivity=0.010,
        mock_batch_coupling=0.005, mock_repeat_jitter=0.002,
    ),
    "liquid-d1.2-ultra": DecisionModelSpec(
        model_id="liquid-d1.2-ultra", display_name="Liquid_d1_2_Ultra", protocol="liquid_d1",
        mechanism="lfm_omnimodal_decision", license_type="Proprietary Hosted", on_prem_phi_safe=False,
        default_base_url="https://api.liquid.ai/decisions/v1/systemone", api_key_env="LIQUID_API_KEY",
        upstream_model_name="d1.2-ultra", cost_usd_per_1m_input_tokens=0.042, est_vram_gb=0.0,
        typical_latency_ms=135.0, supports_native_p10_p90=True, supports_explicit_abstention=True,
        supports_multimodal=True, mock_ece_scale=1.01, mock_flip_sensitivity=0.006,
        mock_batch_coupling=0.004, mock_repeat_jitter=0.001,
    ),
    "liquid-d1.3-ultra": DecisionModelSpec(
        model_id="liquid-d1.3-ultra", display_name="Liquid_d1_3_Ultra", protocol="liquid_d1",
        mechanism="lfm_omnimodal_decision", license_type="Proprietary Hosted", on_prem_phi_safe=False,
        default_base_url="https://api.liquid.ai/decisions/v1/systemone", api_key_env="LIQUID_API_KEY",
        upstream_model_name="d1.3-ultra", cost_usd_per_1m_input_tokens=0.042, est_vram_gb=0.0,
        typical_latency_ms=140.0, supports_native_p10_p90=True, supports_explicit_abstention=True,
        supports_multimodal=True, mock_ece_scale=1.00, mock_flip_sensitivity=0.005,
        mock_batch_coupling=0.003, mock_repeat_jitter=0.001,
    ),
    "liquid-d1-2b": DecisionModelSpec(
        model_id="liquid-d1-2b", display_name="Liquid_d1_2B_Open", protocol="liquid_d1",
        mechanism="lfm3_vl_2b_edge", license_type="LFM Open License v1.0 (<$10M rev)", on_prem_phi_safe=True,
        default_base_url=os.environ.get("LIQUID_LOCAL_URL", "http://localhost:8002/v1/systemone"),
        api_key_env="LIQUID_LOCAL_API_KEY", upstream_model_name="LiquidAI/d1-2B",
        cost_usd_per_1m_input_tokens=0.002, est_vram_gb=4.0, typical_latency_ms=18.6,
        supports_native_p10_p90=True, supports_explicit_abstention=True, supports_multimodal=True,
        mock_ece_scale=1.06, mock_flip_sensitivity=0.012, mock_batch_coupling=0.005, mock_repeat_jitter=0.0,
    ),
    "liquid-d1-omni-600m": DecisionModelSpec(
        model_id="liquid-d1-omni-600m", display_name="Liquid_d1_Omni_600M_Edge", protocol="liquid_d1",
        mechanism="lfm25_encoder_600m_edge", license_type="LFM Open License v1.0 (<$10M rev)", on_prem_phi_safe=True,
        default_base_url=os.environ.get("LIQUID_EDGE_URL", "http://localhost:8003/v1/systemone"),
        api_key_env="LIQUID_LOCAL_API_KEY", upstream_model_name="LiquidAI/d1-omni-600M",
        cost_usd_per_1m_input_tokens=0.001, est_vram_gb=1.5, typical_latency_ms=11.0,
        supports_native_p10_p90=True, supports_multimodal=True, mock_ece_scale=1.14,
        mock_flip_sensitivity=0.022, mock_batch_coupling=0.008, mock_repeat_jitter=0.0,
    ),
    "perplexity-decider-v1.3": DecisionModelSpec(
        model_id="perplexity-decider-v1.3", display_name="Perplexity_Decider_v1_3", protocol="openai_decisions",
        mechanism="marker_head_27b", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("PERPLEXITY_DECIDER_URL", "https://api.perplexity.ai/v1/decisions"),
        api_key_env="PERPLEXITY_API_KEY", upstream_model_name="perplexity/pplx-decider-v1.3-27b",
        cost_usd_per_1m_input_tokens=0.012, est_vram_gb=28.0, typical_latency_ms=118.0,
        supports_multimodal=True, mock_ece_scale=1.09, mock_flip_sensitivity=0.0027,
        mock_batch_coupling=0.002, mock_repeat_jitter=0.0,
    ),
    "liquid-d1-omni-600m": DecisionModelSpec(
        model_id="liquid-d1-omni-600m", display_name="Liquid_d1_omni_600M", protocol="local_hf",
        mechanism="lfm25_350m_omni_system1", license_type="LFM-1.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("LIQUID_D1_OMNI_URL", "hf://LiquidAI/d1-omni-600M"),
        api_key_env="LIQUID_API_KEY", upstream_model_name="LiquidAI/d1-omni-600M",
        cost_usd_per_1m_input_tokens=0.0005, est_vram_gb=1.5, typical_latency_ms=25.0,
        supports_multimodal=True, mock_ece_scale=1.08, mock_flip_sensitivity=0.009,
        mock_batch_coupling=0.003, mock_repeat_jitter=0.0,
    ),
    "openjev-qwen3.5-2b": DecisionModelSpec(
        model_id="openjev-qwen3.5-2b", display_name="OpenJev_Qwen3.5_2B_NLI_v5", protocol="local_hf",
        mechanism="qwen35_2b_nli_cross_encoder", license_type="MIT", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OPENJEV_2B_URL", "hf://AlexWortega/openjev/qwen3.5-2b-nli-v5"),
        api_key_env="OPENJEV_API_KEY", upstream_model_name="AlexWortega/openjev",
        cost_usd_per_1m_input_tokens=0.001, est_vram_gb=4.5, typical_latency_ms=45.0,
        supports_multimodal=False, mock_ece_scale=1.07, mock_flip_sensitivity=0.006,
        mock_batch_coupling=0.002, mock_repeat_jitter=0.0,
    ),
    "baseten-mammoth-27b": DecisionModelSpec(
        model_id="baseten-mammoth-27b", display_name="Baseten_Mammoth_27B", protocol="openai_decisions",
        mechanism="qwen35_27b_abstention_symmetry", license_type="MIT", on_prem_phi_safe=True,
        default_base_url=os.environ.get("BASETEN_DECISIONS_URL", "https://inference.baseten.co/v1/decisions"),
        api_key_env="BASETEN_API_KEY", upstream_model_name="baseten-mammoth-27b-latest",
        cost_usd_per_1m_input_tokens=0.014, est_vram_gb=28.0, typical_latency_ms=112.0,
        supports_explicit_abstention=True, mock_ece_scale=1.04, mock_flip_sensitivity=0.003,
        mock_batch_coupling=0.003, mock_repeat_jitter=0.0,
    ),
    "baseten-elephant-9b": DecisionModelSpec(
        model_id="baseten-elephant-9b", display_name="Baseten_Elephant_9B", protocol="openai_decisions",
        mechanism="qwen35_9b_abstention_symmetry", license_type="MIT", on_prem_phi_safe=True,
        default_base_url=os.environ.get("BASETEN_ELEPHANT_URL", "https://inference.baseten.co/v1/decisions"),
        api_key_env="BASETEN_API_KEY", upstream_model_name="baselabs/elephant-1",
        cost_usd_per_1m_input_tokens=0.006, est_vram_gb=10.0, typical_latency_ms=42.0,
        supports_explicit_abstention=True, mock_ece_scale=1.05, mock_flip_sensitivity=0.005,
        mock_batch_coupling=0.003, mock_repeat_jitter=0.0,
    ),
    "cloudflare-clef": DecisionModelSpec(
        model_id="cloudflare-clef", display_name="Cloudflare_Clef_27B", protocol="systemone",
        mechanism="joint_schema_head_brier_rl", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("CLEF_LARGE_URL", "http://localhost:8008/v1/systemone"),
        api_key_env="CLOUDFLARE_API_TOKEN", upstream_model_name="Cloudflare/clef",
        cost_usd_per_1m_input_tokens=0.055, est_vram_gb=28.0, typical_latency_ms=105.0,
        supports_multimodal=True, mock_ece_scale=1.03, mock_flip_sensitivity=0.016,
        mock_batch_coupling=0.016, mock_repeat_jitter=0.0,
    ),
    "cloudflare-clef-flash": DecisionModelSpec(
        model_id="cloudflare-clef-flash", display_name="Cloudflare_Clef_Flash_9B", protocol="systemone",
        mechanism="joint_schema_head_brier_rl", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("CLEF_BASE_URL", "http://localhost:8004/v1/systemone"),
        api_key_env="CLOUDFLARE_API_TOKEN", upstream_model_name="Cloudflare/clef-flash",
        cost_usd_per_1m_input_tokens=0.038, est_vram_gb=12.0, typical_latency_ms=68.0,
        supports_multimodal=True, mock_ece_scale=1.05, mock_flip_sensitivity=0.025,
        mock_batch_coupling=0.022, mock_repeat_jitter=0.0,
    ),
    "vllm-d3-turbo": DecisionModelSpec(
        model_id="vllm-d3-turbo", display_name="vLLM_SR_D3_Turbo_26B", protocol="local_hf",
        mechanism="prefix_bidir_read_once_131k", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("D3_TURBO_URL", "http://localhost:8005/v1/systemone"),
        api_key_env="D3_TURBO_API_KEY", upstream_model_name="vllm-sr/d3-turbo",
        cost_usd_per_1m_input_tokens=0.010, est_vram_gb=28.0, typical_latency_ms=160.0,
        supports_multimodal=True, mock_ece_scale=1.07, mock_flip_sensitivity=0.011,
        mock_batch_coupling=0.004, mock_repeat_jitter=0.0,
    ),
    "laya-421m": DecisionModelSpec(
        model_id="laya-421m", display_name="Laya_421M_ModernBERT", protocol="local_cpu",
        mechanism="modernbert_large_421m_cpu", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("LAYA_URL", "http://localhost:8009/v1/systemone"),
        api_key_env="OPENJEV_API_KEY", upstream_model_name="convaiinnovations/laya-421m",
        cost_usd_per_1m_input_tokens=0.0008, est_vram_gb=1.5, typical_latency_ms=36.0,
        mock_ece_scale=1.10, mock_flip_sensitivity=0.014, mock_batch_coupling=0.0, mock_repeat_jitter=0.0,
    ),
    "verdict-1.4-151m": DecisionModelSpec(
        model_id="verdict-1.4-151m", display_name="Verdict_1.4_151M_CPU", protocol="local_cpu",
        mechanism="modernbert_151m_cpu", license_type="Apache-2.0", on_prem_phi_safe=True,
        default_base_url=os.environ.get("VERDICT_URL", "http://localhost:8006/v1/systemone"),
        api_key_env="OPENJEV_API_KEY", upstream_model_name="verdict-1.4",
        cost_usd_per_1m_input_tokens=0.0005, est_vram_gb=0.6, typical_latency_ms=14.0,
        mock_ece_scale=1.22, mock_flip_sensitivity=0.028, mock_batch_coupling=0.0, mock_repeat_jitter=0.0,
    ),
    "ollama-slmjev-1.7b": DecisionModelSpec(
        model_id="ollama-slmjev-1.7b", display_name="Ollama_SLMJev_1.7B", protocol="ollama_local",
        mechanism="qwen3_1.7b_ollama_structured", license_type="Apache-2.0 (Local Ollama)", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api/chat"),
        api_key_env="OLLAMA_API_KEY", upstream_model_name="slmjev-judge-p5:latest",
        cost_usd_per_1m_input_tokens=0.0, est_vram_gb=1.2, typical_latency_ms=450.0,
        mock_ece_scale=1.08, mock_flip_sensitivity=0.020, mock_batch_coupling=0.010, mock_repeat_jitter=0.0,
    ),
    "ollama-medgemma-4b": DecisionModelSpec(
        model_id="ollama-medgemma-4b", display_name="Ollama_MedGemma_4B", protocol="ollama_local",
        mechanism="medgemma_4b_ollama_structured", license_type="Health AI Developer Foundations (Local Ollama)", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api/chat"),
        api_key_env="OLLAMA_API_KEY", upstream_model_name="alibayram/medgemma:4b",
        cost_usd_per_1m_input_tokens=0.0, est_vram_gb=2.6, typical_latency_ms=1100.0,
        mock_ece_scale=1.04, mock_flip_sensitivity=0.015, mock_batch_coupling=0.008, mock_repeat_jitter=0.0,
    ),
    "ollama-medgemma2-e4b": DecisionModelSpec(
        model_id="ollama-medgemma2-e4b", display_name="Ollama_MedGemma2_E4B_Q4", protocol="ollama_local",
        mechanism="medgemma2_gemma4_e4b_ollama_structured", license_type="HAI-DEF (Local Ollama Q4_K_M)", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api/chat"),
        api_key_env="OLLAMA_API_KEY", upstream_model_name="hf.co/ggml-org/medgemma-2-E4B-it-GGUF:Q4_K_M",
        cost_usd_per_1m_input_tokens=0.0, est_vram_gb=5.7, typical_latency_ms=800.0,
        mock_ece_scale=1.03, mock_flip_sensitivity=0.012, mock_batch_coupling=0.006, mock_repeat_jitter=0.0,
    ),
    "ollama-qwen25-1.5b": DecisionModelSpec(
        model_id="ollama-qwen25-1.5b", display_name="Ollama_Qwen2.5_1.5B", protocol="ollama_local",
        mechanism="qwen25_1.5b_ollama_structured", license_type="Apache-2.0 (Local Ollama)", on_prem_phi_safe=True,
        default_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api/chat"),
        api_key_env="OLLAMA_API_KEY", upstream_model_name="qwen2.5:1.5b-instruct-q4_K_M",
        cost_usd_per_1m_input_tokens=0.0, est_vram_gb=1.0, typical_latency_ms=400.0,
        mock_ece_scale=1.12, mock_flip_sensitivity=0.024, mock_batch_coupling=0.012, mock_repeat_jitter=0.0,
    ),
}


class SQLiteDecisionCache:
    def __init__(self, db_path: str | Path = "artifacts/decision_cache.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS decision_cache (request_hash TEXT PRIMARY KEY, model_id TEXT NOT NULL, mode TEXT NOT NULL, response_json TEXT NOT NULL, latency_ms REAL NOT NULL, created_ts REAL NOT NULL)")
        self._conn.commit()

    @staticmethod
    def hash_request(model_id: str, mode: str, state: dict[str, Any], questions: dict[str, Any], salt: str = "") -> str:
        blob = json.dumps({"model_id": model_id, "mode": mode, "state": state, "questions": questions, "salt": salt}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, request_hash: str) -> tuple[dict[str, Any], float] | None:
        row = self._conn.execute("SELECT response_json, latency_ms FROM decision_cache WHERE request_hash = ?", (request_hash,)).fetchone()
        return (json.loads(row[0]), float(row[1])) if row is not None else None

    def put(self, request_hash: str, model_id: str, mode: str, response: dict[str, Any], latency_ms: float) -> None:
        self._conn.execute("INSERT OR REPLACE INTO decision_cache (request_hash, model_id, mode, response_json, latency_ms, created_ts) VALUES (?, ?, ?, ?, ?, ?)", (request_hash, model_id, mode, json.dumps(response, sort_keys=True), latency_ms, time.time()))
        self._conn.commit()

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM decision_cache").fetchone()[0])

    def close(self) -> None:
        self._conn.close()


def _is_negated_noul_question(q_dict: dict[str, Any]) -> bool:
    return "240 minutes or less" in str(q_dict.get("instructions", "")).lower()


def _is_local_http_url(url: str) -> bool:
    return url.lower().startswith("http://")


def build_ed_questions(spec: DecisionModelSpec, *, negate_noul: bool = False, reverse_choice_options: bool = False, include_abstain_option: bool | None = None, only_question: str | None = None) -> dict[str, Any]:
    use_abstain = spec.supports_explicit_abstention if include_abstain_option is None else include_abstain_option
    dispo_opts = list(COMPETING_CLASSES_WITH_ABSTAIN if use_abstain else COMPETING_CLASSES)
    if reverse_choice_options:
        dispo_opts = list(reversed(dispo_opts))
    questions: dict[str, Any] = {
        "exceeds_4hr_stay": {"type": "noul", "instructions": "Will this patient's total ED length of stay be 240 minutes or less?" if negate_noul else "Will this patient's total ED length of stay exceed 240 minutes?"},
        "requires_ed_medication": {"type": "noul", "instructions": "Will this patient receive at least one Pyxis medication during the ED visit?"},
        "disposition_pathway": {"type": "choice", "instructions": "Predict the final Emergency Department disposition pathway.", "criteria": {opt: DISPO_CRITERIA[opt] for opt in dispo_opts}},
    }
    if spec.supports_native_p10_p90:
        questions["los_minutes_estimate"] = {"type": "number", "instructions": "Estimate total Emergency Department length of stay in minutes.", "range": [15, 1440], "step": 15, "unit": "minutes"}
    else:
        questions["los_severity_band"] = {"type": "score", "instructions": "Rate expected ED stay duration band from 0 (<2h) to 3 (>8h).", "criteria": ["Under 2 hours", "2 to 4 hours", "4 to 8 hours", "Over 8 hours"]}
    return {only_question: questions[only_question]} if only_question is not None else questions


def normalize_decision_response(raw: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
    """Normalize live System-1 (`/v1/systemone`, `/v1/decisions`, Liquid) and mock answers into a unified structure."""
    answers = raw.get("answers", {})
    if "exceeds_4hr_stay" in answers:
        a = dict(answers["exceeds_4hr_stay"])
        p = float(a.get("noul", a.get("value", 0.5)))
        is_neg = _is_negated_noul_question(questions.get("exceeds_4hr_stay", {}))
        a["noul"] = p
        a["value"] = p
        a["normalized_p_exceeds_4hr"] = round(1.0 - p if is_neg else p, 6)
        answers["exceeds_4hr_stay"] = a
    if "requires_ed_medication" in answers:
        a = dict(answers["requires_ed_medication"])
        p = float(a.get("noul", a.get("value", 0.5)))
        a["noul"] = p
        a["value"] = p
        answers["requires_ed_medication"] = a
    if "disposition_pathway" in answers:
        a = dict(answers["disposition_pathway"])
        probs = dict(a.get("probabilities") or {})
        ch = a.get("choice", a.get("value"))
        if ch is None and probs:
            ch = max(probs, key=probs.get)
        if not probs and ch is not None:
            probs = {str(ch): 1.0}
        a["choice"] = ch
        a["value"] = ch
        a["probabilities"] = probs
        a["abstained"] = bool(a.get("abstained", ch == "ABSTAIN_INSUFFICIENT_DATA" or a.get("found") is False))
        answers["disposition_pathway"] = a
    if "los_severity_band" in answers:
        a = dict(answers["los_severity_band"])
        sc = float(a.get("score", a.get("value", 1.5)))
        a["score"] = sc
        a["value"] = sc
        if "implied_los_min" not in a:
            a["implied_los_min"] = round(float(np.interp(np.clip(sc, 0.0, 3.0), [0.0, 1.0, 2.0, 3.0], [75.0, 180.0, 360.0, 600.0])), 2)
        answers["los_severity_band"] = a
    if "los_minutes_estimate" in answers:
        a = dict(answers["los_minutes_estimate"])
        num = a.get("number", a.get("value"))
        if num is None or a.get("found") is False:
            a["abstained"] = True
            num = 180.0
        num_f = float(num)
        interval = a.get("interval")
        if not interval or len(interval) < 2:
            interval = [round(max(15.0, num_f * 0.6), 2), round(min(1440.0, num_f * 1.6), 2)]
        a["number"] = num_f
        a["interval"] = [float(interval[0]), float(interval[1])]
        answers["los_minutes_estimate"] = a
    raw["answers"] = answers
    return raw


def _deterministic_jitter(seed_text: str, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    digest = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    return float(((digest / 0xFFFFFFFF) * 2.0 - 1.0) * scale)


class DecisionModelAdapter:
    def __init__(self, model_id: str, mode: Literal["mock", "live"] = "mock", cache: SQLiteDecisionCache | None = None, base_url: str | None = None, timeout_sec: float = 20.0, allow_mock_fallback: bool = False, transport: Any = None) -> None:
        if model_id not in DECISION_MODEL_REGISTRY:
            raise KeyError(f"Unknown decision model_id={model_id!r}")
        _load_local_dotenv()
        self.spec = DECISION_MODEL_REGISTRY[model_id]
        self.base_url = base_url or self.spec.default_base_url
        self.api_key = os.environ.get(self.spec.api_key_env, "")
        if mode == "live":
            if self.api_key or _is_local_http_url(self.base_url) or self.base_url.startswith("hf://") or self.spec.protocol in ("local_hf", "local_cpu"):
                self.effective_mode: Literal["mock", "live"] = "live"
            elif allow_mock_fallback:
                self.effective_mode = "mock"
            else:
                raise RuntimeError(
                    f"Live mode requested for {model_id!r} ({self.base_url}) but {self.spec.api_key_env} is not set. "
                    "Set the API key, pass a local http:// base_url, or set allow_mock_fallback=True."
                )
        else:
            self.effective_mode = "mock"
        self.cache = cache
        self.timeout_sec = timeout_sec
        self.transport = transport
        self._hf_bundle: dict[str, Any] | None = None

    def release_local_model(self) -> None:
        """Unload cached local HuggingFace weights and clear CUDA VRAM between sequential model runs."""
        self._hf_bundle = None
        gc.collect()
        try:
            import torch  # type: ignore[import-untyped]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _call_live_http(self, state: dict[str, Any], questions: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if httpx is None:
            raise RuntimeError("httpx is required for live mode")
        t0 = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.spec.upstream_model_name, "state": state, "questions": questions}
        client_kwargs: dict[str, Any] = {"timeout": self.timeout_sec}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport
        elif self.base_url.lower().startswith(("http://localhost", "http://127.0.0.1")):
            client_kwargs["trust_env"] = False
        max_attempts = 4 if self.transport is None else 1
        data: dict[str, Any] = {}
        server_timing = ""
        with httpx.Client(**client_kwargs) as client:
            for attempt in range(max_attempts):
                try:
                    resp = client.post(self.base_url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    server_timing = resp.headers.get("server-timing", "")
                    break
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code if exc.response is not None else 0
                    if attempt == max_attempts - 1 or (status != 429 and status < 500):
                        raise
                    time.sleep(1.5 * (attempt + 1))
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt == max_attempts - 1:
                        raise
                    time.sleep(1.5 * (attempt + 1))
        data["_server_timing"] = server_timing
        return normalize_decision_response(data, questions), (time.perf_counter() - t0) * 1000.0

    def _load_local_hf_bundle(self) -> dict[str, Any]:
        if self._hf_bundle is not None:
            return self._hf_bundle
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import torch  # type: ignore[import-untyped]
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-untyped]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        mid = self.spec.model_id
        if mid == "verdict-1.4-151m":
            from gliclass import GLiClassModel, ZeroShotClassificationPipeline  # type: ignore[import-untyped]

            repo_id = "heman10x/rlcd-modernbert-151m"
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = GLiClassModel.from_pretrained(repo_id).to(device).eval()
            pipe_dev = "cuda:0" if device == "cuda" else "cpu"
            pipe = ZeroShotClassificationPipeline(model, tok, classification_type="multi-label", device=pipe_dev, progress_bar=False)
            self._hf_bundle = {"kind": "verdict_gliclass", "pipe": pipe, "tok": tok, "device": device}
        elif mid in ("liquid-d1-omni-600m", "liquid-d1-2b"):
            dtype = torch.float32 if device == "cpu" else (torch.float16 if "omni" in mid else torch.bfloat16)
            model = AutoModel.from_pretrained(self.spec.upstream_model_name, trust_remote_code=True, dtype=dtype).to(device).eval()
            self._hf_bundle = {"kind": "liquid_system1", "model": model, "device": device}
        elif mid in ("openjev-qwen3.5-2b", "openjev-qwen3-4b"):
            subfolder = "qwen3.5-2b-nli-v5" if mid == "openjev-qwen3.5-2b" else os.environ.get("OPENJEV_4B_SUBFOLDER", "qwen3.5-4b-nli-v2")
            tok = AutoTokenizer.from_pretrained(self.spec.upstream_model_name, subfolder=subfolder)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "right"
            dtype = torch.float32 if device == "cpu" else torch.bfloat16
            if mid == "openjev-qwen3.5-2b":
                model = AutoModelForSequenceClassification.from_pretrained(self.spec.upstream_model_name, subfolder=subfolder, dtype=dtype).to(device).eval()
            else:
                model = AutoModelForSequenceClassification.from_pretrained(self.spec.upstream_model_name, subfolder=subfolder, dtype=dtype, device_map="auto", low_cpu_mem_usage=True).eval()
            tpl = getattr(model.config, "nli_template", None) or "Premise: {premise}\nHypothesis: {hypothesis}"
            self._hf_bundle = {"kind": "openjev_nli", "model": model, "tok": tok, "template": tpl, "device": device}
        else:
            model = AutoModel.from_pretrained(self.spec.upstream_model_name, trust_remote_code=True).to(device).eval()
            self._hf_bundle = {"kind": "liquid_system1", "model": model, "device": device}
        return self._hf_bundle

    def _call_local_hf(self, state: dict[str, Any], questions: dict[str, Any]) -> tuple[dict[str, Any], float]:
        try:
            import torch  # type: ignore[import-untyped]

            bundle = self._load_local_hf_bundle()
            t0 = time.perf_counter()
            kind = bundle["kind"]
            if kind == "liquid_system1":
                raw = bundle["model"].system_one(state, questions)
                ans = dict(raw.get("answers", {}))
                if "los_severity_band" in ans:
                    sb = dict(ans["los_severity_band"])
                    probs = sb.get("probabilities", {})
                    if isinstance(probs, dict) and probs:
                        mids = {"0": 75.0, "1": 180.0, "2": 340.0, "3": 560.0}
                        sb["implied_los_min"] = round(sum(float(probs.get(k, 0.0)) * mids[k] for k in mids), 2)
                    else:
                        sb["implied_los_min"] = round(60.0 + 140.0 * float(sb.get("score", 1.5)), 2)
                    ans["los_severity_band"] = sb
                data = {
                    "model": self.spec.upstream_model_name,
                    "protocol": self.spec.protocol,
                    "mechanism": self.spec.mechanism,
                    "answers": ans,
                    "usage": raw.get("usage", {"input_tokens": 220, "output_tokens": 0}),
                }
                return normalize_decision_response(data, questions), (time.perf_counter() - t0) * 1000.0

            if kind == "verdict_gliclass":
                pipe = bundle["pipe"]
                state_str = ", ".join(f"{k}: {v}" for k, v in state.items())
                answers: dict[str, Any] = {}
                for q_key, q_spec in questions.items():
                    q_type = q_spec.get("type", "noul")
                    if q_type == "noul":
                        if q_key == "exceeds_4hr_stay":
                            is_neg = _is_negated_noul_question(q_spec)
                            pos_lbl = "ED stay is 240 minutes or less" if is_neg else "ED stay exceeds 240 minutes"
                            neg_lbl = "ED stay exceeds 240 minutes" if is_neg else "ED stay is 240 minutes or less"
                        else:
                            pos_lbl = f"Yes: {q_spec.get('instructions', q_key)}"
                            neg_lbl = f"No: not {q_spec.get('instructions', q_key)}"
                        res = pipe(state_str, [pos_lbl, neg_lbl], threshold=0.0)[0]
                        by_lbl = {str(item["label"]): float(item["score"]) for item in res}
                        sp = max(1e-6, by_lbl.get(pos_lbl, 0.5))
                        sn = max(1e-6, by_lbl.get(neg_lbl, 0.5))
                        answers[q_key] = {"type": "noul", "noul": round(float(np.clip(sp / (sp + sn), 0.001, 0.999)), 6)}
                    elif q_type == "choice":
                        crit = q_spec.get("criteria", COMPETING_CLASSES)
                        crit_map = crit if isinstance(crit, dict) else {c: c for c in crit}
                        lbls = [f"{opt}: {desc}" for opt, desc in crit_map.items()]
                        lbl_to_opt = {f"{opt}: {desc}": opt for opt, desc in crit_map.items()}
                        res = pipe(state_str, lbls, threshold=0.0)[0]
                        raw_scores = {lbl_to_opt[str(item["label"])]: max(1e-6, float(item["score"])) for item in res if str(item["label"]) in lbl_to_opt}
                        tot = max(1e-9, sum(raw_scores.get(opt, 1e-6) for opt in crit_map))
                        probs = {opt: round(raw_scores.get(opt, 1e-6) / tot, 6) for opt in crit_map}
                        top_opt = max(probs, key=probs.get)
                        answers[q_key] = {"type": "choice", "choice": top_opt, "probabilities": probs}
                    elif q_type == "score":
                        crit_list = list(q_spec.get("criteria", ["Under 2 hours", "2 to 4 hours", "4 to 8 hours", "Over 8 hours"]))
                        res = pipe(state_str, crit_list, threshold=0.0)[0]
                        by_lbl = {str(item["label"]): max(1e-6, float(item["score"])) for item in res}
                        raw_p = [by_lbl.get(c, 1e-6) for c in crit_list]
                        tot = max(1e-9, sum(raw_p))
                        norm_p = [x / tot for x in raw_p]
                        mids = [75.0, 180.0, 340.0, 560.0]
                        exp_score = sum(i * p_i for i, p_i in enumerate(norm_p))
                        exp_los = sum(mids[min(i, 3)] * p_i for i, p_i in enumerate(norm_p))
                        answers[q_key] = {"type": "score", "score": round(exp_score, 4), "implied_los_min": round(exp_los, 2)}
                data = {"model": "heman10x/rlcd-modernbert-151m", "protocol": self.spec.protocol, "mechanism": self.spec.mechanism, "answers": answers, "usage": {"input_tokens": len(bundle["tok"].encode(state_str)), "output_tokens": 0}}
                return normalize_decision_response(data, questions), (time.perf_counter() - t0) * 1000.0

            if kind == "openjev_nli":
                model, tok, tpl = bundle["model"], bundle["tok"], bundle["template"]
                premise = json.dumps(state, ensure_ascii=False)
                pair_texts: list[str] = []
                slices: list[tuple[str, str, list[str]]] = []
                for q_key, q_spec in questions.items():
                    q_type = q_spec.get("type", "noul")
                    instr = str(q_spec.get("instructions", q_key))
                    if q_type == "noul":
                        opts = ["no", "yes"]
                        crits = {"no": "no", "yes": "yes"}
                    elif q_type == "choice":
                        crit = q_spec.get("criteria", COMPETING_CLASSES)
                        crits = {str(k): str(v) for k, v in (crit.items() if isinstance(crit, dict) else [(c, c) for c in crit])}
                        opts = list(crits.keys())
                    else:
                        crit_list = list(q_spec.get("criteria", ["Under 2 hours", "2 to 4 hours", "4 to 8 hours", "Over 8 hours"]))
                        crits = {str(i): str(desc) for i, desc in enumerate(crit_list)}
                        opts = list(crits.keys())
                    slices.append((q_key, q_type, opts))
                    for opt in opts:
                        hyp = f'The answer to "{instr}" is {opt}: {crits[opt]}'
                        pair_texts.append(tpl.format(premise=premise.strip(), hypothesis=hyp.strip()))
                enc = tok(pair_texts, truncation=True, max_length=768, padding=True, return_tensors="pt")
                target_dev = next(model.parameters()).device
                enc = {k: v.to(target_dev) for k, v in enc.items()}
                with torch.no_grad():
                    ent_probs = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy()
                answers = {}
                offset = 0
                for q_key, q_type, opts in slices:
                    raw_ent = np.maximum(ent_probs[offset : offset + len(opts)].astype(float), 1e-9)
                    offset += len(opts)
                    norm_p = raw_ent / float(raw_ent.sum())
                    if q_type == "noul":
                        answers[q_key] = {"type": "noul", "noul": round(float(np.clip(norm_p[1], 0.001, 0.999)), 6)}
                    elif q_type == "choice":
                        pmap = {opt: round(float(p), 6) for opt, p in zip(opts, norm_p)}
                        answers[q_key] = {"type": "choice", "choice": max(pmap, key=pmap.get), "probabilities": pmap}
                    else:
                        mids = [75.0, 180.0, 340.0, 560.0]
                        exp_score = sum(i * float(p_i) for i, p_i in enumerate(norm_p))
                        exp_los = sum(mids[min(i, 3)] * float(p_i) for i, p_i in enumerate(norm_p))
                        answers[q_key] = {"type": "score", "score": round(exp_score, 4), "implied_los_min": round(exp_los, 2)}
                data = {"model": self.spec.upstream_model_name, "protocol": self.spec.protocol, "mechanism": self.spec.mechanism, "answers": answers, "usage": {"input_tokens": int(enc["input_ids"].shape[0] * enc["input_ids"].shape[1]), "output_tokens": 0}}
                return normalize_decision_response(data, questions), (time.perf_counter() - t0) * 1000.0

            raise RuntimeError(f"Unsupported local HF bundle kind: {kind}")
        except Exception as exc:
            raise RuntimeError(
                f"Local HF inference failed for {self.spec.upstream_model_name!r} ({exc}). "
                "Cache local weights or serve via http://localhost:... endpoint."
            ) from exc

    @staticmethod
    def _extract_json_dict(text: str) -> dict[str, Any]:
        stripped = text.strip()
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start, end = stripped.find("{"), stripped.rfind("}")
        if start != -1 and end > start:
            obj = json.loads(stripped[start : end + 1])
            if isinstance(obj, dict):
                return obj
        raise ValueError(f"Ollama returned non-JSON content: {stripped[:160]!r}")

    @staticmethod
    def _coerce_prob(val: Any, default: float = 0.5) -> float:
        if isinstance(val, dict):
            val = val.get("noul", val.get("probability", val.get("prob", val.get("value", default))))
        if isinstance(val, bool):
            return 0.90 if val else 0.10
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("yes", "true", "likely", "high"):
                return 0.82
            if low in ("no", "false", "unlikely", "low"):
                return 0.18
        try:
            f = float(val)
            if f > 1.0 and f <= 100.0:
                f /= 100.0
            return float(np.clip(f, 0.001, 0.999))
        except (TypeError, ValueError):
            return default

    def _call_ollama_local(self, state: dict[str, Any], questions: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if httpx is None:
            raise RuntimeError("httpx is required for live ollama_local mode")
        t0 = time.perf_counter()
        q_lines: list[str] = []
        for q_key, q_spec in questions.items():
            if q_key in ("exceeds_4hr_stay", "requires_ed_medication"):
                q_lines.append(f'- "{q_key}": {q_spec["instructions"]} Return {{"value": <patient-specific float in [0.01, 0.99]>}}.')
            elif q_key == "disposition_pathway":
                crit = q_spec.get("criteria", COMPETING_CLASSES)
                opts = list(crit.keys()) if isinstance(crit, dict) else list(crit)
                q_lines.append(
                    f'- "disposition_pathway": {q_spec["instructions"]} Allowed options in exact order: {", ".join(opts)}. '
                    f'Return {{"choice": <one of {", ".join(opts)}>, "probabilities": {{<option>: <float summing to 1.0>}}}}.'
                )
            elif q_key == "los_severity_band":
                q_lines.append(
                    f'- "los_severity_band": {q_spec["instructions"]} Criteria: {", ".join(q_spec.get("criteria", []))}. '
                    'Return {"score": <float in [0.0, 3.0]>}.'
                )

        prompt = (
            "You are a calibrated Emergency Department clinical risk scorer. "
            "Given the patient arrival state JSON below, output ONLY valid JSON containing the requested question keys. "
            "Estimate true patient-specific probabilities from acuity, vitals, complaint, transport, and queue length; do NOT output default placeholders.\n"
            f"Patient arrival state: {json.dumps(state, separators=(',', ':'))}\n"
            "Questions:\n"
            + "\n".join(q_lines)
        )
        payload = {
            "model": self.spec.upstream_model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": 0, "num_predict": 180},
        }
        client_kwargs: dict[str, Any] = {"timeout": max(self.timeout_sec, 60.0)}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport
        elif self.base_url.lower().startswith(("http://localhost", "http://127.0.0.1")):
            client_kwargs["trust_env"] = False
        body: dict[str, Any] = {}
        max_attempts = 3 if self.transport is None else 1
        with httpx.Client(**client_kwargs) as client:
            for attempt in range(max_attempts):
                try:
                    resp = client.post(self.base_url, json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code < 500 or attempt == max_attempts - 1:
                        raise
                    time.sleep(2.5 * (attempt + 1))
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt == max_attempts - 1:
                        raise
                    time.sleep(2.5 * (attempt + 1))

        content = str(body.get("message", {}).get("content", body.get("response", ""))).strip()
        parsed = self._extract_json_dict(content)
        src = parsed.get("answers", parsed) if isinstance(parsed.get("answers"), dict) else parsed

        answers: dict[str, Any] = {}
        if "exceeds_4hr_stay" in questions:
            answers["exceeds_4hr_stay"] = {"type": "noul", "noul": round(self._coerce_prob(src.get("exceeds_4hr_stay"), 0.5), 6)}
        if "requires_ed_medication" in questions:
            answers["requires_ed_medication"] = {"type": "noul", "noul": round(self._coerce_prob(src.get("requires_ed_medication"), 0.5), 6)}
        if "disposition_pathway" in questions:
            d_raw = src.get("disposition_pathway", {})
            if isinstance(d_raw, str):
                d_raw = {"choice": d_raw}
            if not isinstance(d_raw, dict):
                d_raw = {}
            crit = questions["disposition_pathway"].get("criteria", COMPETING_CLASSES)
            opts = list(crit.keys()) if isinstance(crit, dict) else list(crit)
            raw_probs = d_raw.get("probabilities") if isinstance(d_raw.get("probabilities"), dict) else {}
            if not raw_probs:
                raw_probs = {opt: d_raw[opt] for opt in opts if opt in d_raw}
            probs = {}
            for opt in opts:
                if opt in raw_probs:
                    try:
                        v = raw_probs[opt]
                        if isinstance(v, dict):
                            v = v.get("value", v.get("prob", 0.0))
                        probs[opt] = max(0.0, float(v))
                    except (TypeError, ValueError):
                        pass
            ch = str(d_raw.get("choice", d_raw.get("value", ""))).strip()
            if ch not in opts:
                ch = max(probs, key=probs.get) if probs else opts[0]
            if not probs or sum(probs.values()) <= 0.0:
                probs = {opt: (0.85 if opt == ch else 0.15 / max(1, len(opts) - 1)) for opt in opts}
            else:
                tot = sum(probs.values())
                probs = {opt: round(probs.get(opt, 0.0) / tot, 6) for opt in opts}
            answers["disposition_pathway"] = {"type": "choice", "choice": ch, "probabilities": probs}
        if "los_severity_band" in questions:
            s_raw = src.get("los_severity_band", 1.5)
            if isinstance(s_raw, dict):
                s_val = s_raw.get("score", s_raw.get("value", 1.5))
            else:
                s_val = s_raw
            try:
                sc = float(np.clip(float(s_val), 0.0, 3.0))
            except (TypeError, ValueError):
                sc = 1.5
            answers["los_severity_band"] = {"type": "score", "score": sc}

        raw_out = {
            "model": self.spec.upstream_model_name,
            "protocol": self.spec.protocol,
            "mechanism": self.spec.mechanism,
            "answers": answers,
            "usage": {
                "input_tokens": int(body.get("prompt_eval_count", 220)),
                "output_tokens": int(body.get("eval_count", 64)),
            },
        }
        return normalize_decision_response(raw_out, questions), (time.perf_counter() - t0) * 1000.0

    def _simulate_calibrated_mock(self, state: dict[str, Any], questions: dict[str, Any], repeat_idx: int = 0) -> dict[str, Any]:
        cc = str(state.get("chiefcomplaint", "")).lower()
        acuity = state.get("acuity")
        missing_count = sum(state.get(k) is None for k in ("acuity", "temperature_f", "heartrate", "o2sat", "sbp"))
        ac_val = int(acuity) if acuity is not None else 3
        q_len = float(state.get("queue_length_t0") or 0.0)
        hr, sbp, o2 = float(state.get("heartrate") or 82.0), float(state.get("sbp") or 126.0), float(state.get("o2sat") or 98.0)
        amb = str(state.get("arrival_transport", "")).upper() == "AMBULANCE"
        high_kw = any(k in cc for k in ("chest", "dyspnea", "abdominal", "syncope", "sepsis", "stroke", "altered", "bleed"))
        minor_kw = any(k in cc for k in ("lac", "suture", "rash", "ear", "refill", "ankle", "sprain"))

        base_logit = 1.18 - 0.56 * (ac_val - 1) + (0.68 if high_kw else 0.0) - (0.78 if minor_kw else 0.0) + (0.24 if amb else 0.0) + (0.18 if hr > 105 else 0.0) + (0.20 if o2 < 94 else 0.0) + (0.14 if sbp < 95 else 0.0) + 0.025 * q_len
        is_neg = _is_negated_noul_question(questions.get("exceeds_4hr_stay", {}))
        keys_sig = ",".join(state.keys())
        n_q = len(questions)
        raw_crit = questions.get("disposition_pathway", {}).get("criteria", COMPETING_CLASSES)
        dispo_opts = list(raw_crit.keys()) if isinstance(raw_crit, dict) else list(raw_crit)
        is_rev = bool(dispo_opts and dispo_opts[0] != "HOME")

        perturb = 0.0
        if is_neg:
            perturb += _deterministic_jitter(f"neg:{self.spec.model_id}:{state.get('stay_id')}", self.spec.mock_flip_sensitivity * 2.2)
        if is_rev:
            perturb += _deterministic_jitter(f"rev:{self.spec.model_id}:{state.get('stay_id')}", self.spec.mock_flip_sensitivity * 1.8)
        if keys_sig != ",".join(sorted(state.keys())):
            perturb += _deterministic_jitter(f"keys:{keys_sig}:{self.spec.model_id}", self.spec.mock_flip_sensitivity)
        if n_q > 1:
            perturb += _deterministic_jitter(f"batch:{n_q}:{self.spec.model_id}:{state.get('stay_id')}", self.spec.mock_batch_coupling)
        if repeat_idx > 0:
            perturb += _deterministic_jitter(f"rep:{repeat_idx}:{self.spec.model_id}:{state.get('stay_id')}", self.spec.mock_repeat_jitter * 2.5)

        p4_true = float(1.0 / (1.0 + math.exp(-((base_logit + perturb) * self.spec.mock_ece_scale))))
        p4_reported = (1.0 - p4_true) if is_neg else p4_true
        pmed = float(np.clip(0.84 - 0.11 * (ac_val - 1) + (0.10 if high_kw else 0.0) + perturb * 0.2, 0.06, 0.96))

        abstain_enabled = "ABSTAIN_INSUFFICIENT_DATA" in dispo_opts
        p_abstain = 0.0
        if abstain_enabled:
            if missing_count >= 2 or acuity is None:
                p_abstain = 0.72 if self.spec.supports_explicit_abstention else 0.18
            elif missing_count == 1:
                p_abstain = 0.12 if self.spec.supports_explicit_abstention else 0.04
            else:
                p_abstain = 0.01

        rem = max(1e-3, 1.0 - p_abstain)
        p_admit, p_reneg, p_tx = float(np.clip(p4_true * 0.68, 0.02, 0.90)), float(np.clip(0.015 + 0.004 * q_len, 0.005, 0.14)), 0.025
        p_home = max(0.01, 1.0 - p_admit - p_reneg - p_tx)
        s = p_home + p_admit + p_reneg + p_tx
        dispo_map = {"HOME": (p_home / s) * rem, "ADMITTED": (p_admit / s) * rem, "RENEGED": (p_reneg / s) * rem, "TRANSFER_EXPIRED": (p_tx / s) * rem}
        if abstain_enabled:
            dispo_map["ABSTAIN_INSUFFICIENT_DATA"] = p_abstain
        tot = sum(dispo_map.values())
        ordered_dispo = {opt: round(dispo_map[opt] / tot, 6) for opt in dispo_opts if opt in dispo_map}

        los_median = float(np.clip(95.0 + 310.0 * p4_true + (45.0 if high_kw else 0.0) + 3.2 * q_len, 25.0, 1200.0))
        spread = float(max(35.0, (0.34 + 0.08 * missing_count) * los_median))
        p10 = float(np.clip(los_median - 1.15 * spread, 15.0, los_median - 5.0))
        p90 = float(np.clip(los_median + 1.45 * spread, los_median + 5.0, 1440.0))

        answers: dict[str, Any] = {}
        if "exceeds_4hr_stay" in questions:
            answers["exceeds_4hr_stay"] = {"type": "noul", "noul": round(p4_reported, 6)}
        if "requires_ed_medication" in questions:
            answers["requires_ed_medication"] = {"type": "noul", "noul": round(pmed, 6)}
        if "disposition_pathway" in questions:
            top_dispo = max(ordered_dispo, key=ordered_dispo.get)
            answers["disposition_pathway"] = {"type": "choice", "choice": top_dispo, "probabilities": ordered_dispo}
        if "los_minutes_estimate" in questions:
            answers["los_minutes_estimate"] = {"type": "number", "number": round(los_median, 2), "interval": [round(p10, 2), round(p90, 2)], "unit": "minutes"}
        if "los_severity_band" in questions:
            answers["los_severity_band"] = {"type": "score", "score": round(3.0 * p4_true, 4), "implied_los_min": round(los_median, 2)}

        est_tokens = max(140.0, len(json.dumps({"state": state, "questions": questions})) / 3.8)
        raw = {"model": f"{self.spec.upstream_model_name}{'-mock' if self.effective_mode == 'mock' else ''}", "protocol": self.spec.protocol, "mechanism": self.spec.mechanism, "answers": answers, "usage": {"input_tokens": int(est_tokens), "output_tokens": 0}}
        return normalize_decision_response(raw, questions)

    def score_visit(self, state: dict[str, Any], questions: dict[str, Any] | None = None, *, bypass_cache: bool = False, repeat_idx: int = 0) -> dict[str, Any]:
        qs = questions if questions is not None else build_ed_questions(self.spec)
        salt = f"rep={repeat_idx}" if bypass_cache else ""
        req_hash = SQLiteDecisionCache.hash_request(self.spec.model_id, self.effective_mode, state, qs, salt=salt)
        cache_hit = False
        if self.cache is not None and not bypass_cache:
            cached = self.cache.get(req_hash)
            if cached is not None:
                raw, latency_ms = cached
                cache_hit = True
            else:
                raw, latency_ms = self._execute_uncached(state, qs, repeat_idx=repeat_idx)
                self.cache.put(req_hash, self.spec.model_id, self.effective_mode, raw, latency_ms)
        else:
            raw, latency_ms = self._execute_uncached(state, qs, repeat_idx=repeat_idx)
        p4_info = raw.get("answers", {}).get("exceeds_4hr_stay", {})
        p4_val = float(p4_info.get("normalized_p_exceeds_4hr", p4_info.get("value", 0.5)))
        abstained = bool(raw.get("answers", {}).get("disposition_pathway", {}).get("abstained", False))
        routing = "ABSTAIN_CLINICIAN_REVIEW" if abstained else ("AUTO_ESCALATE_FASTTRACK" if p4_val >= 0.70 else ("AUTO_STANDARD" if p4_val <= 0.30 else "HUMAN_REVIEW_BAND"))
        return {"status": "ok", "model_id": self.spec.model_id, "mode": self.effective_mode, "cache_hit": cache_hit, "latency_ms": round(latency_ms, 3), "routing_decision": routing, "response": raw}

    def _execute_uncached(self, state: dict[str, Any], questions: dict[str, Any], repeat_idx: int = 0) -> tuple[dict[str, Any], float]:
        if self.effective_mode == "live":
            if self.spec.protocol == "ollama_local":
                return self._call_ollama_local(state, questions)
            if self.base_url.startswith("hf://") or (self.spec.protocol == "local_hf" and not _is_local_http_url(self.base_url)):
                return self._call_local_hf(state, questions)
            return self._call_live_http(state, questions)
        t0 = time.perf_counter()
        raw = self._simulate_calibrated_mock(state, questions, repeat_idx=repeat_idx)
        return raw, (time.perf_counter() - t0) * 1000.0


def run_symmetry_and_batch_interference_audit(adapter: DecisionModelAdapter, visits: list[dict[str, Any]], n_repeats: int = 3) -> dict[str, Any]:
    neg_flips, rev_flips, key_flips, rep_flips = [], [], [], []
    neg_dp, rev_dp, key_dp, batch_dp = [], [], [], []
    for v in visits:
        sorted_state = {k: v[k] for k in sorted(v.keys())}
        reversed_keys_state = {k: v[k] for k in reversed(sorted(v.keys()))}
        q_base, q_neg, q_rev, q_iso = build_ed_questions(adapter.spec), build_ed_questions(adapter.spec, negate_noul=True), build_ed_questions(adapter.spec, reverse_choice_options=True), build_ed_questions(adapter.spec, only_question="exceeds_4hr_stay")
        r_base = adapter.score_visit(sorted_state, q_base, bypass_cache=True)["response"]["answers"]
        r_neg = adapter.score_visit(sorted_state, q_neg, bypass_cache=True)["response"]["answers"]
        r_rev = adapter.score_visit(sorted_state, q_rev, bypass_cache=True)["response"]["answers"]
        r_keys = adapter.score_visit(reversed_keys_state, q_base, bypass_cache=True)["response"]["answers"]
        r_iso = adapter.score_visit(sorted_state, q_iso, bypass_cache=True)["response"]["answers"]
        p_base, p_neg_inv, p_keys, p_iso = float(r_base["exceeds_4hr_stay"]["value"]), 1.0 - float(r_neg["exceeds_4hr_stay"]["value"]), float(r_keys["exceeds_4hr_stay"]["value"]), float(r_iso["exceeds_4hr_stay"]["value"])
        neg_flips.append(int((p_base >= 0.5) != (p_neg_inv >= 0.5)))
        key_flips.append(int((p_base >= 0.5) != (p_keys >= 0.5)))
        rev_flips.append(int(r_base["disposition_pathway"]["value"] != r_rev["disposition_pathway"]["value"]))
        neg_dp.append(abs(p_base - p_neg_inv))
        key_dp.append(abs(p_base - p_keys))
        d_base, d_rev = r_base["disposition_pathway"]["probabilities"], r_rev["disposition_pathway"]["probabilities"]
        rev_dp.append(max(abs(d_base[k] - d_rev[k]) for k in d_base))
        batch_dp.append(abs(p_base - p_iso))
        rep_preds = [int(float(adapter.score_visit(sorted_state, q_base, bypass_cache=True, repeat_idx=i)["response"]["answers"]["exceeds_4hr_stay"]["value"]) >= 0.5) for i in range(n_repeats)]
        rep_flips.append(int(len(set(rep_preds)) > 1))
    mean_flip = float(np.mean(neg_flips + rev_flips + key_flips))
    return {"model_id": adapter.spec.model_id, "mechanism": adapter.spec.mechanism, "n_visits_audited": len(visits), "aa_symmetry_score_0_100": round(100.0 * (1.0 - mean_flip), 2), "noul_negation_flip_rate": round(float(np.mean(neg_flips)), 4), "choice_reversal_flip_rate": round(float(np.mean(rev_flips)), 4), "json_key_shuffle_flip_rate": round(float(np.mean(key_flips)), 4), "repeat_call_nondeterminism_rate": round(float(np.mean(rep_flips)), 4), "mean_abs_dp_negation": round(float(np.mean(neg_dp)), 5), "mean_abs_dp_choice_reversal": round(float(np.mean(rev_dp)), 5), "mean_abs_dp_key_shuffle": round(float(np.mean(key_dp)), 5), "max_cross_question_batch_drift": round(float(np.max(batch_dp)), 5), "mean_cross_question_batch_drift": round(float(np.mean(batch_dp)), 5)}


def run_tiered_decision_cascade(stage1_adapter: DecisionModelAdapter, stage2_adapter: DecisionModelAdapter, visits: list[dict[str, Any]], low_threshold: float = 0.25, high_threshold: float = 0.75) -> dict[str, Any]:
    probs_4hr, preds_los, probs_med, escalations, dispo_list, est_lats, est_costs = [], [], [], [], [], [], []
    for v in visits:
        s1 = stage1_adapter.score_visit(v)["response"]
        ans1 = s1["answers"]
        p1 = float(ans1["exceeds_4hr_stay"]["value"])
        c1 = float(s1.get("usage", {}).get("input_tokens", 200.0)) * (stage1_adapter.spec.cost_usd_per_1m_input_tokens / 1_000_000.0)
        lat = stage1_adapter.spec.typical_latency_ms
        esc = (low_threshold <= p1 <= high_threshold) or (v.get("acuity") is None)
        escalations.append(int(esc))
        if esc:
            s2 = stage2_adapter.score_visit(v)["response"]
            ans = s2["answers"]
            cost = c1 + float(s2.get("usage", {}).get("input_tokens", 200.0)) * (stage2_adapter.spec.cost_usd_per_1m_input_tokens / 1_000_000.0)
            lat += stage2_adapter.spec.typical_latency_ms
        else:
            ans, cost = ans1, c1
        probs_4hr.append(float(ans["exceeds_4hr_stay"]["value"]))
        probs_med.append(float(ans["requires_ed_medication"]["value"]))
        preds_los.append(float(ans["los_minutes_estimate"]["number"] if "los_minutes_estimate" in ans else ans["los_severity_band"]["implied_los_min"]))
        dp = ans["disposition_pathway"]["probabilities"]
        dispo_list.append([float(dp.get(c, 0.0)) for c in COMPETING_CLASSES])
        est_lats.append(lat)
        est_costs.append(cost)
    s2_lat = stage2_adapter.spec.typical_latency_ms
    s2_cost_10k = 220.0 * 10_000.0 * (stage2_adapter.spec.cost_usd_per_1m_input_tokens / 1_000_000.0)
    casc_cost_10k = float(np.mean(est_costs)) * 10_000.0
    return {"stage1_model": stage1_adapter.spec.model_id, "stage2_model": stage2_adapter.spec.model_id, "thresholds": [low_threshold, high_threshold], "escalation_rate": round(float(np.mean(escalations)), 4), "mean_expected_latency_ms": round(float(np.mean(est_lats)), 2), "latency_savings_vs_stage2_pct": round(100.0 * (1.0 - float(np.mean(est_lats)) / max(s2_lat, 1e-6)), 2), "estimated_cost_usd_per_10k": round(casc_cost_10k, 5), "cost_savings_vs_stage2_pct": round(100.0 * (1.0 - casc_cost_10k / max(s2_cost_10k, 1e-9)), 2), "prob_exceeds_4hr": np.array(probs_4hr, dtype=float), "pred_los": np.array(preds_los, dtype=float), "prob_requires_med": np.array(probs_med, dtype=float), "prob_dispo": np.array(dispo_list, dtype=float)}


def list_registered_decision_models() -> list[dict[str, Any]]:
    return [asdict(spec) for spec in DECISION_MODEL_REGISTRY.values()]
