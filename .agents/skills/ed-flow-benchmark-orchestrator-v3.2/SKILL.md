---
name: ed-flow-benchmark-orchestrator-v3
description: Orchestrate, audit, build, test, and benchmark multi-paradigm Emergency Department patient waiting time and flow pipelines on MIMIC-IV-ED, MIMIC-IV-ED Demo, and MC-MED across classical/survival/queueing/ML models and a multi-architecture System-1 decision model suite (Jev 1.14, OpenJev DiffusionGemma and Qwen3 pointer heads, Liquid AI d1.2/d1.2-ultra/d1.3-ultra/d1-2B/d1-omni-600M, Perplexity Decider v1.3, Baseten Mammoth 27B/Elephant 9B, Cloudflare Clef/Clef-flash, vLLM-SR D3 Turbo, Laya, and Verdict) with AA-Symmetry invariance, cross-question batch interference, AA Decision Score, native p10-p90 vs MAPIE CQR intervals, tiered cascades, subgroup fairness, and FastMCP in Antigravity Neon Orchestrator. Use whenever designing, auditing, preprocessing, modeling, simulating, testing, or evaluating ED patient flow, triage prediction, crowding surges, or open-source vs proprietary System-1 decision models.
---

# ed-flow-benchmark-orchestrator-v3

Build, test, and audit leak-free, multi-paradigm Emergency Department (ED) waiting time, crowding, and triage decision benchmarks in Antigravity Neon Orchestrator using DuckDB, Polars, SimPy/Ciw digital twins, a pluggable multi-vendor System-1 `DecisionModelAdapter` registry, MAPIE CQR vs. native `p10-p90` intervals, Offline RL DR-OPE, and TRIPOD+AI statistical and fairness evaluation.

## When to Use

- Auditing or executing ED patient flow, length-of-stay (LOS), triage acuity, medication dispensing, or competing-risk disposition benchmarks on MIMIC-IV-ED, MIMIC-IV-ED Demo, or MC-MED.
- Comparing proprietary and open-weight System-1 decision models (Jev 1.14, OpenJev DiffusionGemma 26B and Qwen3 4B/8B, Liquid AI d1.2/d1.2-ultra/d1.3-ultra/d1-2B/d1-omni-600M, Perplexity Decider v1.3, Baseten Mammoth 27B/Elephant 9B, Cloudflare Clef/Clef-flash, vLLM-SR D3 Turbo, Laya 421M, Verdict 151M) against AR(1)/SARIMAX, TFT/PatchTST, DTMC/CTMC/Coxian Phase-Type, SimPy DES, Hawkes SDE, CoxPH/AFT/DeepHit, LightGBM/CatBoost/TabPFN, and Clinical_ModernBERT.
- Auditing decision models for AA-Symmetry prompt/option-order invariance, repeat-call serving non-determinism, cross-question batch interference, explicit clinical abstention on missing vitals, and tiered edge-to-cloud cascades.
- Deploying the bundled FastMCP server (`scripts/ed_flow_bench_mcp.py`) and pytest CI suite (`tests/test_leakage_and_models.py`) inside Antigravity Neon Orchestrator.

## Bundled Resources

- `scripts/run_all_benchmarks.py`: Single-command unified orchestrator that validates one canonical patient-disjoint cohort, runs `02b_traditional_and_tsfm_baselines.py` + `03_models_benchmark.py`, performs strict 1:1 `stay_id` merging, invokes `04_evaluate_tripod_ai.py`, and exports the Antigravity Neon Master Prompt.
- `prompts/ANTIGRAVITY_NEON_MASTER_PROMPT.md`: Copy-paste-ready Antigravity IDE Orchestrator (Neon High Effort) Master Prompt pre-wired with MCP tools, leakage gates, and unified verification commands.
- `tests/test_run_all_benchmarks.py`: End-to-end integration test verifying unified leaderboard merging and figure generation.

- `scripts/02b_traditional_and_tsfm_baselines.py`: Traditional OR/biostatistics + 2026 TSFM baseline suite (`RA`, `95P`, `ES`, `LES`, `HOL`, `QLs`, `Q-Lasso`, `Erlang-C/A/R`, `NEWS2`, `ESI`, `Log-Gamma GLM`, `Spline GAM`, `Fine-Gray IPCW`, `VAR`, `TimesFM 3.0/2.5`, `Chronos-2`).
- `tests/test_traditional_and_tsfm_baselines.py`: Unit & mathematical invariant tests for NEWS2 RCP thresholds, Erlang-C/A/R, Q-Lasso, Fine-Gray CIF, VAR, and TSFM intervals.

- `scripts/decision_adapters.py`: Pluggable `DecisionModelAdapter` registry supporting 5 wire protocols (`/v1/systemone`, OpenAI `/v1/decisions`, Liquid API with native `number` `p10-p90` range, local HF/ONNX, and CPU ModernBERT), SHA-256 SQLite response caching, explicit clinical abstention, AA-Symmetry and batch-interference auditors, and a 2-stage tiered cascade runner.
- `scripts/ed_flow_bench_mcp.py`: Production FastMCP server exposing 9 tools (`audit_mimic_ed_leakage_and_schema`, `build_meds_timeline_and_splits`, `run_simpy_digital_twin`, `score_decision_model`, `score_jev_system_one`, `run_symmetry_and_batch_audit`, `run_tiered_cascade_eval`, `solve_ctmc_absorbing_los`, and `evaluate_statistical_rigor`).
- `scripts/03_models_benchmark.py`: End-to-end 10-paradigm + multi-architecture System-1 training pipeline with Track B SimPy digital-twin replay, native Liquid `p10-p90` vs. MAPIE CQR intervals, tiered cascades, d3rlpy DiscreteCQL / DR-OPE, and hardware Pareto logging.
- `scripts/04_evaluate_tripod_ai.py`: TRIPOD+AI evaluation suite computing AUROC, PR-AUC, Brier, 15-bin ECE (pre/post Temperature Scaling), AA Decision Score (`50 * (1 + Acc - Brier)`), Joint All-Pass Visit Consistency (`AA-Paperclip` analog), native `p10-p90` vs. CQR comparison, Sun & Xu paired DeLong tests (non-nested), LRT and Wald tests (nested lift), Modified Diebold-Mariano tests, Decision Curve Analysis, TRIPOD+AI subgroup fairness/safety tables, and Pareto frontier plots.
- `tests/test_leakage_and_models.py`: Comprehensive pytest suite verifying zero `subject_id` split overlap, post-discharge `diagnosis` quarantine, `pyxis` `med_rn` deduplication, Celsius normalization, adapter caching, Liquid `p10-p90` bounds, Mammoth abstention, AA-Symmetry, AA Decision Score, tiered cascades, DeLong vs. LRT guards, and FastMCP in-memory dispatch.
- `references/leakage_and_schema_rules.md`: MIMIC-IV-ED, MC-MED, and MEDS schema invariants, 12-model System-1 architecture and license matrix, and statistical/fairness checklists.
- `references/mcp_config_and_pyproject.md`: Antigravity `mcp_config.json`, `pyproject.toml`, vLLM structured-decision serving commands, and environment variable template.

## Verification Commands

- `uv sync`
- `uv run pytest tests/test_leakage_and_models.py -v`
- `uv run mcp dev scripts/ed_flow_bench_mcp.py`
- `uv run python scripts/03_models_benchmark.py --output-dir artifacts/benchmark_run --decision-mode mock --seed 42`
- `uv run python scripts/04_evaluate_tripod_ai.py --input-dir artifacts/benchmark_run --report-dir artifacts/tripod_report`
