# Antigravity IDE Master Prompt — Orchestrator (Neon High Effort)
## Multi-Paradigm Emergency Department Waiting Time, Crowding & System-1 Decision Benchmark (`ed-flow-benchmark-orchestrator-v3.2`)

You are the **Antigravity Neon Orchestrator** executing a publication-grade Emergency Department (ED) patient flow and clinical decision benchmark spanning **1917 analytical Erlang queueing** through **late-2026 Time-Series Foundation Models (TSFMs)** and **multi-architecture non-autoregressive System-1 decision models**.

---

### 1. Environment, Workspace & MCP Binding
1. Confirm the skill folder `.agents/skills/ed-flow-benchmark-orchestrator-v3.2/` is mounted and register `mcp_config.json` (`ed-flow-benchmark-v3` FastMCP server on `scripts/ed_flow_bench_mcp.py`).
2. Sync the reproducible Python environment:
   ```bash
   uv sync --extra tsfm
   ```
3. Verify all 9 FastMCP tools (`audit_mimic_ed_leakage_and_schema`, `build_meds_timeline_and_splits`, `run_simpy_digital_twin`, `score_decision_model`, `score_jev_system_one`, `run_symmetry_and_batch_audit`, `run_tiered_cascade_eval`, `solve_ctmc_absorbing_los`, `evaluate_statistical_rigor`) via:
   ```bash
   uv run mcp dev scripts/ed_flow_bench_mcp.py
   ```

---

### 2. Mandatory Pre-Training Leakage & Schema Gate (Fail-Closed)
Before running any training or API scoring step, execute the leakage gate:
1. Call MCP tool `audit_mimic_ed_leakage_and_schema(data_dir="<MIMIC_IV_ED_DIR>")`.
2. Assert all **five non-negotiable clinical & temporal invariants**:
   - **Zero `diagnosis` leakage:** Quarantine post-discharge ICD billing tables (`diagnosis`) from all arrival/triage feature matrices.
   - **Pyxis `(stay_id, med_rn)` deduplication:** Collapse multi-GSN rows before computing `time_to_first_med_min`, and exclude dispensations charted after `outtime`.
   - **Triage cleaning without silent drops:** Normalize Celsius temperatures (`< 45`) to Fahrenheit, coerce free-text `pain` safely to `NULL`, and preserve missing `acuity`/vitals rows with an explicit `has_missing_vitals` indicator.
   - **4-state competing risks:** Preserve all 8 `edstays.disposition` labels grouped into `HOME`, `ADMITTED`, `RENEGED` (`LWBS`, `ELOPED`, `AMA`), and `TRANSFER_EXPIRED`.
   - **Date-shift & patient-split isolation:** Never compute inter-patient rolling queues from raw shifted MIMIC-IV-ED (`2100–2200`) or MC-MED (`2150–2350`) timestamps; split strictly disjointly by `subject_id` (0 train/val/test overlap) and use Track B digital-twin replay for physical queue spillover.
3. Run the automated verification gate:
   ```bash
   uv run pytest tests/ -v
   ```
   **Stop and fix any failure before proceeding to Stage 3.**

---

### 3. Unified Execution DAG (`scripts/run_all_benchmarks.py`)
Run the unified orchestrator so **Track A (observational MIMIC-IV-ED / MC-MED)** and **Track B (calibrated multiclass priority queueing digital twin)** share one canonical patient-disjoint cohort and merge 1-to-1 on `stay_id`:

```bash
uv run python scripts/run_all_benchmarks.py \
  --features-parquet data/processed/mimic_ed_benchmark_features.parquet \
  --output-dir artifacts/unified_v32_run \
  --decision-mode mock \
  --decision-models jev-1.14.0,openjev-diffusiongemma-26b,openjev-qwen3-4b,liquid-d1.2-ultra,liquid-d1-2b,perplexity-decider-v1.3,baseten-mammoth-27b,cloudflare-clef-flash,verdict-1.4-151m \
  --n-beds 28 \
  --n-sim-hours 720 \
  --seed 42
```

*(For live on-premise PHI-safe runs, switch `--decision-mode live` after launching `vllm serve Cloudflare/clef-flash --port 8004`, `vllm serve baselabs/mammoth-1 --port 8007`, and `openjev` Docker containers. Never transmit unmasked PHI to hosted commercial APIs without an active BAA/PDPA DPA.)*

---

### 4. Required Benchmark Coverage (All 4 Lineages in One Unified Leaderboard)
Verify that `artifacts/unified_v32_run/tripod_report/tripod_ai_report.md` and `benchmark_summary.csv` contain complete metrics for:
1. **Track B Real-Time Operational Heuristics:** `Rolling Average (3h)`, `95th Percentile (3h)`, `Exponential Smoothing (0.3)`, `LES`, `HOL`, `QLs`, and `Q-Lasso` (reporting MSE % reduction vs. `RA`).
2. **Track B Analytical Queueing & Econometrics/TSFMs:** `Erlang-C`, `Erlang-A` (with LWBS abandonment under 1.6x surge), `Erlang-R` diurnal MOL + QED staffing, multivariate `VAR`, and zero-shot `TimesFM 3.0` + `Chronos-2` (`p10–p90` coverage/width).
3. **Track A Classical Clinical & Biostatistics:** `NEWS2 (RCP 2017 Scale 1)`, `ESI 5-Level`, `Log-Gamma GLM`, `Spline Gamma GAM`, and `Fine-Gray IPCW Competing Risks`.
4. **Track A/B 10-Paradigm ML, Survival, DES & Multi-Architecture System-1 Suite:** `AR(1)`, `SARIMAX`, `PatchTST`, `TFT`, `DTMC`, `CTMC`, `Coxian Phase-Type`, `SimPy DES + PM4Py`, `Hawkes Crowding SDE`, `CoxPH`, `XGBoost AFT`, `DeepHit`, `LightGBM Gamma`, `CatBoost Native Text`, `TabPFN-3.5`, `Clinical_ModernBERT`, all selected System-1 decision models (`OpenJev`, `Liquid d1.2`/`d1-2B`, `Decider v1.3`, `Mammoth 27B`, `Clef-Flash`, `Verdict 151M`, `Jev 1.14`), the 2-stage **Tiered Cascade**, and the **Hybrid Sys1 + MAPIE CQR + Offline RL DR-OPE** stack.

---

### 5. Statistical Rigor, Decision Index & Safety Sign-Off Checklist
Before declaring the benchmark complete, inspect `artifacts/unified_v32_run/tripod_report/` and confirm:
- **Calibration & Decision Score:** Brier and 15-bin ECE reported both pre- and post-validation Temperature Scaling; models ranked by **AA Decision Score** $= 50 \times (1 + \text{Accuracy} - \text{Brier})$ plus **All-Pass Visit Consistency** (`AA-Paperclip` analog).
- **Correct Hypothesis Tests:** Sun & Xu paired DeLong used **strictly** for non-nested AUROCs; Likelihood Ratio (LRT) & Wald tests used for nested feature lift (`Hybrid_NoSys1_Base` $\to$ `+ System-1`); Harvey-Leybourne-Newbold Modified Diebold-Mariano used for LOS MSE/MAE differences.
- **Invariance & Interference:** `symmetry_and_batch_audit.json` confirms option-reversal, `Noul`-negation, JSON key-shuffle, 3x repeat-call non-determinism, and isolated vs. batched cross-question drift.
- **Uncertainty & Subgroup Fairness:** `interval_comparison.csv` compares `MAPIE` CQR 90% intervals against Liquid native `[p10, p90]` intervals; `subgroup_fairness.csv` slices AUROC, ECE, FNR on `>4h` stays, and High-Confidence Error Rate across ESI 1–5, Sex, Arrival Transport, and Missing Vitals.
- **Publication Figures Present:** `calibration_curves.png`, `error_by_congestion_decile.png`, `decision_curves.png`, and `pareto_latency_vs_decision_score.png`.
