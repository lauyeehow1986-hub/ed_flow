# ED Flow Benchmark Orchestrator (`ed-flow-benchmark-orchestrator-v3.2`)

Leak-free, multi-paradigm Emergency Department (ED) waiting time, crowding, and clinical decision benchmark spanning **1917 analytical Erlang queueing (C/A/R)** through **2026 Time-Series Foundation Models** and **non-autoregressive / local LLM System-1 decision models**, audited under **TRIPOD+AI**.

**Interactive GitHub Pages Report:** [`docs/index.html`](docs/index.html) *(automatically published from `docs/` via [`.github/workflows/pages.yml`](.github/workflows/pages.yml))*

> **Disclaimer:** Research and capacity-planning benchmark only — **not** for clinical diagnosis or patient triage decision-making.

---

## Headline Empirical Results

### 1. Open-Source & Wave 1 Parity Benchmarks (`Isfahan 143k`, `Pooled NHAMCS 63k`, & `MIMIC-IV-ED Demo`)

| Cohort | Target | Best Model | AUROC | PR-AUC | AA Decision Score | Brier / ECE (Cal) | Key Takeaway |
|---|---|---|---:|---:|---:|---:|---|
| **Isfahan Teaching Hospital EHR** (`143,516` stays, `n_test=21,529`) | **Inpatient Admission** (`49.5%`) | **`TabPFN4_API` (`v4_default`)** / `LightGBM_Triage` / `CatBoost` | **0.8603** / 0.8592 / 0.8586 | **0.8450** / 0.8423 | **81.46** / 81.44 | **0.1517** / **0.0086** | `TabPFN-4` (`ctx=50k`) statistically beats `CatBoost` (`0.8586`, DeLong $p=0.0203$); on-prem `TabM` (`0.8555`), `RealMLP` (`0.8536`), `EBM` (`0.8499`), `TabPFN v3.5` (`0.8448`), `TabICL v2` (`0.8440`) follow closely |
| **Isfahan Teaching Hospital EHR** (`143,516` stays, `n_test=21,529`) | **Multi-Day Stay (`≥24h`)** (`65.5%`) | `CatBoost_NativeText` / `XGBoost_Triage` | **0.8867** / 0.8865 | 0.9331 | **84.87** | 0.1260 / **0.0081** | Proves the `0.70–0.75` ceiling was multi-hospital survey data sparsity, not model capacity |
| **Pooled CDC NHAMCS 2019–2022** (`63,019` visits, `n_test=15,321` temporal) | `LOS > 4h` | **`TabPFN4_API` (`v4_default`)** / `CatBoost_NativeText` | **0.7061** / 0.7043 | **0.5733** / 0.5730 | **72.64** / 72.62 | **0.2094** / 0.0334 | All 7 Wave 1 models (`TabPFN-4`, `CatBoost`, `RealMLP` `0.7008`, `TabM` `0.6996`, `EBM` `0.6979`, `TabPFN v3.5` `0.6978`, `TabICL v2` `0.6959`) cluster within `0.010` AUROC—proving a true survey entropy floor |
| **CDC NHAMCS 2022** (51 beds, `n_test=1,658`) | `LOS > 4h` | **`TabICL_v2`** / **`TabPFN_Local v3.5`** / `TabPFN-4 API` / `CatBoost` | **0.6975** / 0.6952 / 0.6927 / 0.6882 | **0.6205** / 0.6125 | **71.75** (`TabPFN v3.5`) / 71.54 | **0.2188** / 0.0283 | On-prem `TabICL v2` (`0.6975`) & `TabPFN v3.5` (`0.6952`) lead all Wave 1 (`TabM` `0.6872`, `EBM` `0.6823`, `RealMLP` `0.6769`), core 21 baselines, & zero-shot System-1/LLMs (`Liquid d1.3-ultra` `0.6501` / `157.85m` MAE; `MedGemma 4B` `0.5372`) |
| **CDC NHAMCS 2022 `WAITTIME > 60m`** (`n_test=1,334`) | `Wait > 60m` | `CatBoost_NativeText` | **0.6138** | 0.2131 | 86.63 | 0.1227 | `ESI_5Level_TriageOnly` inverts (`0.4597`) because sickest patients jump the queue |
| **MIMIC-IV-ED Demo v2.2** (`n_test=41`, `87.8% >4h`) | `LOS > 4h` | `XGBoost_AFT` / `TabICL_v2` / `RealMLP_GPU` | **0.7500** / 0.6722 | **0.9581** / 0.9494 | **87.78** (`CatBoost`) / 87.62 | 0.1224 / 0.1257 | `TabICL v2` & `RealMLP` (`0.6722`) + local `TabPFN v3.5` (`0.6389`) beat `CatBoost` (`0.5333`) on small-N tabular triage |

> **Clinical PHI Governance:** Cloud APIs (`TabPFN4_API` via `tabpfn-client` and `Liquid_d1_3_Ultra` via `api.liquid.ai`) were evaluated strictly on publicly released, de-identified datasets (`Isfahan Open EHR`, `CDC NHAMCS`, `MIMIC-IV-ED Demo`). For private hospital EHR data containing PHI, deploy **on-premise GPU/CPU parity models** (`TabPFN_Local v3.5`, `TabICL v2`, `TabM_GPU`, `RealMLP_GPU`, `EBM_GlassBox`, `CatBoost`, `LightGBM`, local HF System-1, or local Ollama).

### 2. Live Hosted `Liquid d1.3-ultra`, GPU HuggingFace & On-Prem Ollama System-1 Benchmarks

Every cohort in [`docs/index.html`](docs/index.html) now includes **all 6 local System-1 / Ollama models** plus hosted flagship **`Liquid_d1_3_Ultra`** (`live_api` on de-identified cohorts), yielding `34 / 18 / 34 / 34` executed models per cohort:

| Runtime / Cohort (`n`) | Model | Mode | AUROC | Brier | AA Score | AA-Symmetry | Key Observation / Latency |
|---|---|---|---:|---:|---:|---:|---|
| Liquid API Tier 1A Pooled (`200`) | **`Liquid_d1_3_Ultra`** (`d1.3-ultra`) | `live_api` | **0.6620** | **0.2225** | **71.63** | **96.67** (`n=20`) | **+0.126 over all local System-1/LLMs** (`p=0.989` vs LightGBM, `p=0.180` vs CatBoost); `32%` All-Pass (`342.8 ms`, `$0.0032` total) |
| Liquid API NHAMCS 2022 (`200`) | **`Liquid_d1_3_Ultra`** (`d1.3-ultra`) | `live_api` | **0.6501** | **0.2308** | **68.96** | **96.67** (`n=20`) | **Lowest NHAMCS 2022 LOS MAE (`157.85m`)**; beats `XGBoost_AFT` (`0.6445`) & **85% Surge D10** native `p10–p90` cov (`345.2 ms`) |
| Ollama Tier 1B Isfahan (`100`) | **`Ollama_MedGemma2_E4B_Q4`** (`medgemma-2-E4B-it-GGUF:Q4_K_M`) | `live_ollama` | **0.7273** | 0.2632 | **69.34** | 58.33 (`n=12`) | **+0.056 over MedGemma 1** (`5,337.5 ms`), yet $p=0.0176$ below `CatBoost` (`0.8608`) & `100%` negation flip |
| Ollama Tier 1B Isfahan (`100`) | `Ollama_MedGemma_4B` (`alibayram/medgemma:4b`) | `live_ollama` | 0.6715 | 0.4530 | 52.35 | 72.22 (`n=12`) | Second-strongest zero-shot LLM on admission (`5,360.0 ms`, DeLong $p=0.000453$ vs `CatBoost` `0.8608`) |
| GPU Tier 1B Isfahan (`200`) | `OpenJev_Qwen3.5_2B_NLI_v5` | `live_gpu_hf` | 0.6311 | 0.4565 | 51.67 | 65.0 (`n=20`) | **0.0%** choice-reversal flip (`529.9 ms`), DeLong $p < 10^{-6}$ vs `CatBoost` (`0.8623`) |
| Liquid API Tier 1B Isfahan (`200`) | `Liquid_d1_3_Ultra` (`d1.3-ultra`) | `live_api` | 0.6284 | 0.3233 | 59.33 | **96.67** (`n=20`) | Conservative **79.5%** `ABSTAIN_INSUFFICIENT_DATA` on sparse Isfahan EHR inputs (`348.8 ms`, `$0.0034`) |
| GPU Tier 1B Isfahan (`200`) | `Verdict_1.4_151M_CPU` / `Liquid_d1_omni_600M` | `live_gpu_hf` | 0.6225 / 0.5747 | 0.2771 / **0.2501** | 61.64 / 65.50 | 55.0 (`n=20`) | **0.0%** key-shuffle & **0.000** batch drift (`55.7 ms`) / fastest GPU System-1 (`39.8 ms`) |
| Ollama Tier 1B Isfahan (`100`) | `Ollama_SLMJev_1.7B` (`slmjev-judge-p5:latest`) | `live_ollama` | 0.4740 | 0.3786 | 56.07 | 63.89 (`n=12`) | Below chance on admission (`3,453.6 ms`, DeLong $p < 10^{-12}$ vs `CatBoost` `0.8608`) |
| Tier 1A Local (`200` / `100`) | `OpenJev 2B` / `MedGemma 4B` / `MedGemma 2 E4B` / `Liquid 600M` / `Verdict 151M` / `SLMJev 1.7B` | `live_gpu_hf` / `live_ollama` | 0.5357 / 0.5222 / 0.5086 / 0.5066 / 0.4884 / 0.4549 | 0.2528 / 0.3135 / 0.2903 / 0.3367 / 0.2400 / 0.3292 | 61.61 / 59.82 / 60.48 / 53.42 / 68.50 / 62.04 | 55.0–72.2 | Local zero-shot models trail `Liquid_d1_3_Ultra` (`0.6620`) by `-0.126` AUROC on 4h boarding |
| CDC NHAMCS 2022 Local (`100` / `200`) | `MedGemma 4B` / `Verdict 151M` / `OpenJev 2B` / `SLMJev 1.7B` / `MedGemma 2 E4B` / `Liquid 600M` | `live` | 0.5372 / 0.5159 / 0.4987 / 0.4826 / 0.4703 / 0.4584 | 0.3079 / 0.2488 / 0.2528 / 0.3231 / 0.3193 / 0.2751 | 60.10 / 65.56 / 61.61 / 61.34 / 58.04 / 57.99 | `MedGemma 4B` 72.22 | Trail `CatBoost` (`0.7042`) & `Liquid_d1_3_Ultra` (`0.6501`) |
| MIMIC-IV-ED Demo (`41`) | `SLMJev 1.7B` / `MedGemma 2 E4B` / `Liquid 600M` / `Verdict 151M` / `Liquid d1.3-ultra` / `MedGemma 4B` / `OpenJev 2B` | `live` | **0.6194** / 0.5528 / 0.5000 / 0.4778 / 0.4556 / 0.4444 / 0.4389 | 0.6390 / 0.4215 / 0.1894 / 0.3259 / 0.2383 / **0.1723** / 0.2844 | 24.15 / 37.46 / 78.33 / 39.80 / 68.57 / **80.41** / 47.98 | `Liquid d1.3` **96.67** | `Liquid_d1_3_Ultra` leads All-Pass (`24.39%`), MAE (`205.63m`), & `100%` Surge D10 native `p10–p90` cov |

*(Run `uv run --no-sync python scripts/run_wave1_parity_eval.py` for Wave 1 + native `amazon/chronos-2`, `uv run --no-sync python scripts/run_live_system1_eval.py` for Tier 1A/1B GPU & MedGemma 2 evals, `uv run --no-sync python scripts/run_live_cross_cohort_parity.py` for local cross-cohort parity, or `uv run --no-sync python scripts/run_live_liquid_d13_eval.py` with `LIQUID_API_KEY=...` in `.env` — note `Liquid_d1_3_Ultra` is cloud-hosted `live_api` and was evaluated strictly on de-identified open cohorts.)*

### 3. Uncertainty Quantification (`MAPIE_CQR`), Track B Queueing & Native `Chronos-2`
- **Conformal Intervals:** `MAPIE_CQR` (90% nominal) achieved **91.38%** overall coverage (`92.07%` Surge D10) on NHAMCS 2022 (`1,024.46m` width) and **87.95%** overall (`85.57%` Surge D10) with **33.7% tighter intervals** (`678.65m` width) on Pooled NHAMCS (`63,019`).
- **Native `amazon/chronos-2` (`n_test_hours=217`):** Genuine cached `Chronos2Pipeline` with exogenous `hour_of_day` on the 45-bed calibrated SimPy hourly stream achieved **`MAE=1.43m`**, **`RMSE=5.03m`**, and **98.16% empirical `p10–p90` coverage** (`8.68m` mean interval width, `1.94s`).
- **Track B Wait Estimation (`n=2,693`):** `Q_Lasso` (`35.50m` MAE, `5,023.21` MSE) cut MSE by **72.3%** vs. `Rolling_Average_3h` (`18,134.23` MSE).
- **Capacity Calibration:** Scaling NHAMCS SimPy from `32` beds (`4,781.7m` simulated wait) to empirically calibrated **`51` beds** (`2022` single-year) or **`45` beds** (`2019–2022` pooled, `target_rho=0.82`) stabilized simulated waits at **`20.60m`** / **`26.13m`**.

### 4. Stage-1 Liquid `d1.3-ultra` Phenotyping -> Stage-2 EBM / Survival / Tabular Ablation
Rather than predicting outcomes zero-shot, we tested whether extracting **8 orthogonal continuous $t_0$ clinical & resource phenotypes** with **Liquid `d1.3-ultra`** (`output_tokens=0`, cached in SQLite) improves downstream `EBM_GlassBox`, `CoxPH_Survival`, `XGBoost_AFT`, `CatBoost_NativeText`, `LightGBM`, and `TabICL_v2` across **3,000 live ED visits** (`$0.03159` on Pooled NHAMCS `n=1,500`; `$0.032753` on Isfahan `n=1,500`; **`$0.064343`** total, `~345ms/visit`, identical `n_val=200 / n_test=500` splits):

| Cohort & Regime | Stage-2 Family | Arm A (Struct) | Arm B (+Text) | Arm C (+8 Pheno) | Arm D (Full) | Key Paired Test & Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Pooled NHAMCS (`Full_800`)** | `CoxPH_Survival` | 0.6405 | 0.6657 | **0.6766** | **0.6831** | `C vs A`: +0.0360 (**DeLong p=0.0297**, LRT `p=0.000011`); `C-index 0.5951 -> 0.6287` |
| **Pooled NHAMCS (`Full_800`)** | `XGBoost_AFT` / `TabICL_v2` | 0.6084 / 0.6332 | 0.6289 / — | **0.6497 / 0.6663** | 0.6318 / — | AFT `+0.0413` (LRT `p=0.000048`), TabICL `+0.0331` (LRT `p=0.000046`) |
| **Pooled NHAMCS (`Full_800`)** | `EBM_GlassBox` / `CatBoost` | 0.6396 / 0.6153 | 0.6561 / 0.6455 | 0.6450 / 0.6338 | **0.6669 / 0.6588** | `D vs B` LRT `p=0.0187` (EBM) and `p=0.00083` (CatBoost) |
| **Pooled NHAMCS (`SmallN_150`)** | `CoxPH_Survival` | 0.6189 | 0.6047 | **0.6535** | 0.6366 | **+0.0488 vs SVD text (DeLong p=0.0028)**, `p=0.0083` vs Arm A |
| **Isfahan 143k (`Full_800`)** | `CatBoost_NativeText` | 0.7457 | **0.8074** | 0.7423 | 0.8025 | Coded hospital complaint tokens dominate (`C` below `B`, DeLong `p=6e-6`) |
| **Isfahan 143k (`Full_800`)** | `EBM_GlassBox` / `TabICL_v2` | 0.7262 / 0.7517 | 0.7737 / — | 0.7265 / **0.7569** | **0.7757** / — | Retain site tokens alongside phenotypes (`Arm D` highest EBM & Small-N CatBoost `0.7656`) |

**Calibration vs `TabPFN v4 API` (Pooled NHAMCS, `n_train=800`, Platt on val only):** `CoxPH_Survival` + 8 phenotypes Brier `0.2188` / 15-bin ECE `0.0682` vs `TabPFN4_API` + 8 phenotypes Brier `0.2206` / ECE `0.0721` (structured-only: CoxPH `0.2251 / 0.0586`, TabPFN `0.2251 / 0.0666`). Differences are within noise at `n_test=500`; TabPFN's ECE of `0.0334` at ~32k rows reflects training size. Run `scripts/run_stage1_phenotyping_ablation.py --tabpfn4-only` (cached phenotypes, requires `TABPFN_TOKEN`) to reproduce; outputs in `artifacts/stage1_phenotyping_ablation/tabpfn4_api_n800_calibration.{csv,json}`.

Reproduce without re-incurring Stage-1 API cost using cached phenotypes or run fresh via `scripts/run_stage1_phenotyping_ablation.py`:

```powershell
uv run --no-sync python scripts/run_stage1_phenotyping_ablation.py
```

---

## Quickstart

```powershell
# 1. Install dependencies
uv sync --extra tsfm

# 2. Run the full test suite (33 tests: leakage gates, Tier 1/2 ingesters, .env loader, Erlang, orchestrator, MCP App)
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
