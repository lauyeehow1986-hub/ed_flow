# ED Flow Benchmark Orchestrator (`ed-flow-benchmark-orchestrator-v3.2`)

Leak-free, multi-paradigm Emergency Department (ED) waiting time, crowding, and clinical decision benchmark spanning **1917 analytical Erlang queueing (C/A/R)** through **2026 Time-Series Foundation Models** and **non-autoregressive / local LLM System-1 decision models**, audited under **TRIPOD+AI**.

**Live GitHub Pages Report:** https://lauyeehow1986-hub.github.io/ed-flow-benchmark/ *(served from [`docs/`](docs/index.html) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml))*

> **Disclaimer:** Research and capacity-planning benchmark only — **not** for clinical diagnosis or patient triage decision-making.

---

## Headline Empirical Results

### 1. Open-Source Benchmarks (`Isfahan 143k`, `Pooled NHAMCS 63k`, & `MIMIC-IV-ED Demo`)

| Cohort | Target | Best Model | AUROC | PR-AUC | AA Decision Score | Brier / ECE (Cal) | Key Takeaway |
|---|---|---|---:|---:|---:|---:|---|
| **Isfahan Teaching Hospital EHR** (`143,516` stays, `n_test=21,529`) | **Inpatient Admission** (`49.5%`) | `LightGBM_Triage` / `CatBoost_NativeText` | **0.8592** / 0.8583 | 0.8423 | **81.44** | 0.1523 / **0.0089** | Single-hospital EHR + physiological ratios beats `TriageGrade_Only` (`0.6278`) by `+0.2305` (DeLong $p < 10^{-10}$) |
| **Isfahan Teaching Hospital EHR** (`143,516` stays, `n_test=21,529`) | **Multi-Day Stay (`≥24h`)** (`65.5%`) | `CatBoost_NativeText` / `XGBoost_Triage` | **0.8867** / 0.8865 | 0.9331 | **84.87** | 0.1260 / **0.0081** | Proves the `0.70–0.75` ceiling was multi-hospital survey data sparsity, not model capacity |
| **Pooled CDC NHAMCS 2019–2022** (`63,019` visits, `n_test=15,321` temporal) | `LOS > 4h` | `CatBoost_NativeText` / `Hybrid_NoSys1_Base` | **0.7039** / 0.7036 | 0.5738 | **72.68** | 0.2108 / 0.0409 | Multi-year pooling + `RFV1–RFV3` lifts NHAMCS AUROC (`0.6882 -> 0.7039`) & shrinks `MAPIE_CQR` width 33.7% (`678.7m`) |
| **CDC NHAMCS 2022** (51 beds, `n_test=1,658`) | `LOS > 4h` | `CatBoost_NativeText` | **0.6882** | 0.6074 | **70.40** | 0.2211 / 0.0423 | Tabular GBDT beats System-1 mocks (`0.614–0.617`) & `NEWS2` (`0.5428`) |
| **CDC NHAMCS 2022 `WAITTIME > 60m`** (`n_test=1,334`) | `Wait > 60m` | `CatBoost_NativeText` | **0.6138** | 0.2131 | 86.63 | 0.1227 | `ESI_5Level_TriageOnly` inverts (`0.4597`) because sickest patients jump the queue |
| **MIMIC-IV-ED Demo v2.2** (`n_test=41`, `87.8% >4h`) | `LOS > 4h` | `XGBoost_AFT` | **0.7500** | 0.9581 | 81.61 | 0.1727 | Parametric survival / `Hawkes_CrowdingSDE` (`0.7389`) beat `CatBoost` (`0.5278`) on tiny splits |

### 2. Live On-Prem Ollama vs. Trained Baselines & AA-Symmetry

| Cohort (`n`) | Model | Mode | AUROC | Brier | AA-Symmetry (0–100) | Negation / Reversal Failure |
|---|---|---|---:|---:|---:|---|
| NHAMCS (`100`) | `CatBoost_NativeText` | `trained_baseline` | **0.7042** | 0.2237 | — | — |
| NHAMCS (`100`) | `Ollama_MedGemma_4B` (`alibayram/medgemma:4b`) | `live_ollama` | 0.5372 | 0.3079 | **72.22** (`n=12`) | 66.7% choice-reversal flip (`p=0.008995` vs CatBoost) |
| NHAMCS (`100`) | `Ollama_SLMJev_1.7B` (`slmjev-judge-p5:latest`) | `live_ollama` | 0.4826 | 0.3231 | **63.89** (`n=12`) | 100.0% negation flip (`p=0.004975` vs CatBoost) |
| MIMIC Demo (`41`) | `Ollama_SLMJev_1.7B` / `Ollama_MedGemma_4B` | `live_ollama` | 0.6194 / 0.4444 | 0.6390 / 0.1723 | **66.67** / **66.67** (`n=10`) | 90% negation flip / 50% choice reversal |

### 3. Uncertainty Quantification (`MAPIE_CQR` vs. Native `p10–p90`) & Track B Queueing
- **Conformal Intervals:** `MAPIE_CQR` (90% nominal) achieved **91.38%** overall coverage (`92.07%` Surge D10) on NHAMCS 2022 (`1,024.46m` width) and **87.95%** overall (`85.57%` Surge D10) with **33.7% tighter intervals** (`678.65m` width) on Pooled NHAMCS (`63,019`), while uncalibrated native `p10–p90` collapsed to **44.0–47.5%** overall and **33.3–34.2%** in surges.
- **Track B Wait Estimation (`n=2,693`):** `Q_Lasso` (`35.50m` MAE, `5,023.21` MSE) cut MSE by **72.3%** vs. `Rolling_Average_3h` (`18,134.23` MSE).
- **Capacity Calibration:** Scaling NHAMCS SimPy from `32` beds (`4,781.7m` simulated wait) to empirically calibrated **`51` beds** (`2022` single-year) or **`45` beds** (`2019–2022` pooled, `target_rho=0.82`) stabilized simulated waits at **`20.60m`** / **`26.13m`**.

---

## Quickstart

```powershell
# 1. Install dependencies
uv sync --extra tsfm

# 2. Run the full test suite (31 tests: leakage gates, Tier 1/2 ingesters, Erlang, orchestrator, MCP App)
uv run --no-sync pytest tests/ -v

# 3. Run Tier 1 open cohorts (Pooled CDC NHAMCS 63k & Isfahan 143k)
uv run python scripts/ingest_nhamcs_ed.py --input-dtas "data/open_nhamcs_pooled/ED2019-stata.dta,data/open_nhamcs_pooled/ed2020-stata.dta,data/open_nhamcs_pooled/ed2021-stata.dta,data/open_nhamcs_2022/ed2022-stata.dta" --split-mode temporal --output-dir data/processed/nhamcs_2019_2022_pooled
uv run python scripts/ingest_isfahan_ed.py --data-dir data/open_isfahan_ed --output-dir data/processed/isfahan_143k_ed
uv run python scripts/eval_isfahan_143k.py

# 4. Run Tier 2 PhysioNet cohorts (requires your CITI-credentialed PhysioNet account)
$env:PHYSIONET_USER="<your_username>"; $env:PHYSIONET_PASS="<your_password>"
uv run python scripts/download_tier2_physionet.py --dataset both

# 5. Build the Antigravity SEP-1865 MCP App bundle & launch FastMCP server
node mcp_app/build.mjs
uv run python scripts/ed_flow_bench_mcp.py
```

---

## Data Governance & Privacy
Raw **CDC NHAMCS** Stata archives and **PhysioNet MIMIC-IV-ED Demo** files, SQLite/DuckDB caches, and `.parquet` artifacts are excluded via [`.gitignore`](.gitignore) and are **never committed** to this repository. Use [`scripts/ingest_nhamcs_ed.py`](scripts/ingest_nhamcs_ed.py) and [`scripts/ed_flow_bench_mcp.py`](scripts/ed_flow_bench_mcp.py) (`build_meds_timeline_and_splits`) locally to reproduce datasets cleanly.
