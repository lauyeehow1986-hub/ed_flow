# ED Flow Benchmark Orchestrator (`ed-flow-benchmark-orchestrator-v3.2`)

Leak-free, multi-paradigm Emergency Department (ED) waiting time, crowding, and clinical decision benchmark spanning **1917 analytical Erlang queueing (C/A/R)** through **2026 Time-Series Foundation Models** and **non-autoregressive / local LLM System-1 decision models**, audited under **TRIPOD+AI**.

**Live GitHub Pages Report:** https://lauyeehow1986-hub.github.io/ed-flow-benchmark/ *(served from [`docs/`](docs/index.html) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml))*

> **Disclaimer:** Research and capacity-planning benchmark only — **not** for clinical diagnosis or patient triage decision-making.

---

## Headline Empirical Results

### 1. Open-Source Benchmarks (`LOS > 4h` & Real Observed `WAITTIME > 60m`)

| Cohort | Best Track A Model | AUROC | PR-AUC | AA Decision Score | Brier (Cal) | Key Takeaway |
|---|---|---:|---:|---:|---:|---|
| **CDC NHAMCS 2022** (Calibrated 51 beds, `n_test=1,658`) | `CatBoost_NativeText` | **0.6882** | 0.6074 | **70.40** | 0.2211 | Tabular GBDT beats System-1 mocks (`0.614–0.617`) & `NEWS2` (`0.5428`) |
| **CDC NHAMCS 2022 `WAITTIME > 60m`** (`n_valid=13,083`, `n_test=1,334`) | `CatBoost_NativeText` | **0.6138** | 0.2131 | 86.63 | 0.1227 | `ESI_5Level_TriageOnly` inverts (`0.4597`) because sickest patients jump the queue |
| **MIMIC-IV-ED Demo v2.2** (`n_test=41`, `87.8% >4h`) | `XGBoost_AFT` | **0.7500** | 0.9581 | 81.61 | 0.1727 | Parametric survival / `Hawkes_CrowdingSDE` (`0.7389`) beat `CatBoost` (`0.5278`) on tiny splits |

### 2. Live On-Prem Ollama vs. Trained Baselines & AA-Symmetry

| Cohort (`n`) | Model | Mode | AUROC | Brier | AA-Symmetry (0–100) | Negation / Reversal Failure |
|---|---|---|---:|---:|---:|---|
| NHAMCS (`100`) | `CatBoost_NativeText` | `trained_baseline` | **0.7042** | 0.2237 | — | — |
| NHAMCS (`100`) | `Ollama_MedGemma_4B` (`alibayram/medgemma:4b`) | `live_ollama` | 0.5372 | 0.3079 | **72.22** (`n=12`) | 66.7% choice-reversal flip (`p=0.008995` vs CatBoost) |
| NHAMCS (`100`) | `Ollama_SLMJev_1.7B` (`slmjev-judge-p5:latest`) | `live_ollama` | 0.4826 | 0.3231 | **63.89** (`n=12`) | 100.0% negation flip (`p=0.004975` vs CatBoost) |
| MIMIC Demo (`41`) | `Ollama_SLMJev_1.7B` / `Ollama_MedGemma_4B` | `live_ollama` | 0.6194 / 0.4444 | 0.6390 / 0.1723 | **66.67** / **66.67** (`n=10`) | 90% negation flip / 50% choice reversal |

### 3. Uncertainty Quantification (`MAPIE_CQR` vs. Native `p10–p90`) & Track B Queueing
- **Conformal Intervals:** `MAPIE_CQR` (90% nominal) achieved **91.38%** overall coverage and **92.07%** Surge Decile-10 coverage (`1,024.46m` / `982.32m` mean width), while uncalibrated native `p10–p90` collapsed to **47.35–47.53%** overall and **34.15%** in surges.
- **Track B Wait Estimation (`n=2,693`):** `Q_Lasso` (`35.50m` MAE, `5,023.21` MSE) cut MSE by **72.3%** vs. `Rolling_Average_3h` (`18,134.23` MSE).
- **Capacity Calibration:** Scaling NHAMCS SimPy from `32` beds (`4,781.7m` simulated wait) to empirically calibrated **`51` beds** (`target_rho=0.82`) reduced simulated wait to **`20.60m`** (`7.38%` LWBS) and reduced `SimPy_DES_PM4Py` MAE by **97.6%** (`7,802.61m` -> `190.24m`).

---

## Quickstart

```powershell
# 1. Install dependencies
uv sync --extra tsfm

# 2. Run the full test suite (28 tests: leakage gates, Erlang invariants, orchestrator, MCP App)
uv run --no-sync pytest tests/ -v

# 3. Ingest public CDC NHAMCS 2022 or run unified orchestrator
uv run python scripts/ingest_nhamcs_ed.py --help
uv run python scripts/run_all_benchmarks.py --help

# 4. Build the Antigravity SEP-1865 MCP App bundle & inspect FastMCP server
node mcp_app/build.mjs
uv run python scripts/ed_flow_bench_mcp.py
```

---

## Data Governance & Privacy
Raw **CDC NHAMCS** Stata archives and **PhysioNet MIMIC-IV-ED Demo** files, SQLite/DuckDB caches, and `.parquet` artifacts are excluded via [`.gitignore`](.gitignore) and are **never committed** to this repository. Use [`scripts/ingest_nhamcs_ed.py`](scripts/ingest_nhamcs_ed.py) and [`scripts/ed_flow_bench_mcp.py`](scripts/ed_flow_bench_mcp.py) (`build_meds_timeline_and_splits`) locally to reproduce datasets cleanly.
