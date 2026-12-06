# Unified TRIPOD+AI & System-1 Decision Index ED Patient Flow Report (v3.2)

- **Test Cohort:** 1658 ED visits (`>4h` prevalence: 43.79%) | **Total Models Evaluated:** 32

## 1. Unified Track A Leaderboard (Traditional Clinical/Biostat + ML/Survival + 13 System-1 & Hybrid)

| model                             | paradigm                 | mode     | on_prem_phi_safe   |   auroc |   pr_auc |   f1_0.5 |   brier_raw |   brier_cal |   ece_raw |   ece_cal |   aa_decision_score |   all_pass_visit_acc |   mae_all |   rmse_all |   mae_normal |   mae_surge_d10 |   net_benefit_0.30 |   latency_ms |   cost_usd_10k |
|:----------------------------------|:-------------------------|:---------|:-------------------|--------:|---------:|---------:|------------:|------------:|----------:|----------:|--------------------:|---------------------:|----------:|-----------:|-------------:|----------------:|-------------------:|-------------:|---------------:|
| CatBoost_NativeText               | 7_TabularML              | native   | True               |  0.6882 |   0.6082 |   0.5044 |      0.2217 |      0.2211 |    0.0437 |    0.0322 |               70.4  |               0.3347 |    195    |     388.32 |       196.62 |          181.19 |             0.2232 |      69.8658 |        0       |
| LightGBM_Gamma                    | 7_TabularML              | native   | True               |  0.6475 |   0.5711 |   0.4159 |      0.2355 |      0.231  |    0.0727 |    0.0331 |               69.39 |               0.3245 |    192.42 |     395.24 |       194.24 |          176.91 |             0.2126 |       9.007  |        0       |
| Hybrid_Sys1_CQR_MDP               | 10_HybridStack           | native   | True               |  0.6789 |   0.6063 |   0.3384 |      0.2277 |      0.2276 |    0.073  |    0.071  |               69.05 |             nan      |    198.85 |     391.13 |       200.87 |          181.62 |             0.2164 |       5.6496 |        0       |
| Hybrid_NoSys1_Base                | 10_HybridStack           | native   | True               |  0.6786 |   0.6063 |   0.3333 |      0.2278 |      0.2277 |    0.0768 |    0.0692 |               68.96 |             nan      |    198.85 |     391.13 |       200.87 |          181.62 |             0.2162 |       0      |        0       |
| XGBoost_AFT                       | 6_SurvivalCompetingRisks | native   | True               |  0.6373 |   0.5645 |   0.4182 |      0.234  |      0.2324 |    0.0454 |    0.0248 |               68.75 |             nan      |    185.9  |     403.89 |       187.79 |          169.74 |             0.2064 |       4.2884 |        0       |
| Clinical_ModernBERT_Control       | 8_ClinicalNLP            | fallback | True               |  0.6439 |   0.5723 |   0.4126 |      0.2332 |      0.2312 |    0.0552 |    0.0327 |               68.69 |             nan      |    196.47 |     386.95 |       197.69 |          186.07 |             0.2111 |       1.8409 |        0       |
| Spline_Gamma_GAM                  | 0_ClassicalBiostat       | native   | True               |  0.6208 |   0.5489 |   0.357  |      0.2415 |      0.2363 |    0.0728 |    0.0306 |               67.98 |             nan      |    199.45 |     389.7  |       201.56 |          181.45 |             0.197  |       0.25   |        0       |
| CoxianPhaseType_2Phase            | 3_MarkovPhaseType        | native   | True               |  0.6072 |   0.5056 |   0.2672 |      0.234  |      0.234  |    0.0174 |    0.0175 |               67.79 |             nan      |    196.07 |     392.25 |       198.21 |          177.79 |             0.2143 |       0.1569 |        0       |
| CTMC_Expm                         | 3_MarkovPhaseType        | native   | True               |  0.6069 |   0.5039 |   0.2672 |      0.2346 |      0.2341 |    0.0119 |    0.0113 |               67.79 |             nan      |    197.5  |     392.25 |       199.6  |          179.58 |             0.2143 |       0.1569 |        0       |
| DTMC_15min                        | 3_MarkovPhaseType        | native   | True               |  0.6069 |   0.5039 |   0.2672 |      0.2344 |      0.2342 |    0.0161 |    0.015  |               67.78 |             nan      |    197.5  |     392.25 |       199.6  |          179.58 |             0.2143 |       0.1569 |        0       |
| ESI_5Level_TriageOnly             | 0_ClinicalScore          | native   | True               |  0.6072 |   0.5056 |   0.2672 |      0.2387 |      0.2359 |    0.0663 |    0.0444 |               67.7  |             nan      |    197.8  |     391.8  |       200.01 |          178.99 |             0.2143 |       0.05   |        0       |
| CoxPH_Survival                    | 6_SurvivalCompetingRisks | native   | True               |  0.6338 |   0.5551 |   0.2763 |      0.2367 |      0.2352 |    0.0636 |    0.0533 |               67.7  |             nan      |    197.12 |     388.26 |       198.9  |          181.88 |             0.2112 |       1.2186 |        0       |
| Hawkes_CrowdingSDE                | 5_PointProcessSDE        | native   | True               |  0.6132 |   0.5315 |   0.2672 |      0.2389 |      0.2362 |    0.0675 |    0.0492 |               67.68 |             nan      |    197.78 |     392.5  |       199.87 |          179.93 |             0.2143 |       0.4251 |        0       |
| Log_Gamma_GLM                     | 0_ClassicalBiostat       | native   | True               |  0.6255 |   0.5498 |   0.3307 |      0.2399 |      0.2351 |    0.0822 |    0.0474 |               67.62 |             nan      |    195.72 |     388.37 |       197.43 |          181.19 |             0.2113 |       0.25   |        0       |
| FineGray_CompetingRisks           | 0_ClassicalBiostat       | native   | True               |  0.5846 |   0.5122 |   0.213  |      0.2457 |      0.2415 |    0.0681 |    0.0303 |               66.75 |             nan      |    195.72 |     388.37 |       197.43 |          181.19 |             0.1977 |       0.25   |        0       |
| DeepHit_CompetingRisks            | 6_SurvivalCompetingRisks | native   | True               |  0.6563 |   0.5689 |   0      |      0.2425 |      0.2414 |    0.0831 |    0.0896 |               66.04 |             nan      |    197.06 |     397.66 |       198.99 |          180.56 |             0.1972 |      41.2312 |        0       |
| NEWS2_RCP2017_Bedside             | 0_ClinicalScore          | native   | True               |  0.5428 |   0.4658 |   0      |      0.2504 |      0.2462 |    0.068  |    0.0178 |               65.8  |             nan      |    204.16 |     402.61 |       206.07 |          187.86 |             0.197  |       0.05   |        0       |
| PatchTST                          | 2_DeepForecasting        | fallback | True               |  0.5324 |   0.4542 |   0      |      0.2503 |      0.2462 |    0.0677 |    0.0181 |               65.8  |             nan      |    731.05 |     792.34 |       750.76 |          562.92 |             0.197  |       1.7833 |        0       |
| TemporalFusionTransformer         | 2_DeepForecasting        | fallback | True               |  0.5344 |   0.459  |   0      |      0.2504 |      0.2463 |    0.0676 |    0.0177 |               65.79 |             nan      |    724.52 |     785.25 |       745.79 |          543.07 |             0.197  |       1.8632 |        0       |
| SARIMAX(1,0,1)(1,0,1,24)          | 1_TimeSeries             | native   | True               |  0.5284 |   0.4563 |   0      |      0.2505 |      0.2463 |    0.0677 |    0.0175 |               65.79 |             nan      |    747.62 |     808.34 |       762.86 |          617.66 |             0.197  |       8.2427 |        0       |
| AR(1)                             | 1_TimeSeries             | native   | True               |  0.5292 |   0.4539 |   0      |      0.2506 |      0.2463 |    0.0678 |    0.0174 |               65.79 |             nan      |    718.89 |     782.53 |       736.29 |          570.45 |             0.197  |       0.26   |        0       |
| SimPy_DES_PM4Py                   | 4_QueueingDES            | native   | True               |  0.5574 |   0.4667 |   0.6302 |      0.4282 |      0.2563 |    0.4022 |    0.1484 |               64.36 |             nan      |   7802.61 |    9508.32 |      7767.44 |         8102.62 |             0.197  |       6.1046 |        0       |
| Jev_1.14_SystemOne                | 9_System1DecisionModels  | mock     | False              |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |     145      |        0.13816 |
| OpenJev_DiffusionGemma_26B        | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |      94      |        0.02632 |
| Verdict_1.4_151M_CPU              | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |      14      |        0.00164 |
| Cloudflare_Clef_Flash_9B          | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |      68      |        0.125   |
| Baseten_Mammoth_27B               | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |     112      |        0.04981 |
| Perplexity_Decider_v1_3           | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |     118      |        0.03948 |
| Liquid_d1_2B_Open                 | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |      18.6    |        0.00701 |
| Liquid_d1_2_Ultra                 | 9_System1DecisionModels  | mock     | False              |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |     135      |        0.14711 |
| OpenJev_Qwen3_4B_Pointer          | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |      28      |        0.01316 |
| Tiered_Cascade_Verdict_to_Decider | 9_System1Cascade         | mock     | True               |  0.5    |   0.4379 |   0.6091 |      0.5621 |      0.3767 |    0.5621 |    0.3614 |               53.06 |               0.1001 |    932.97 |     968.3  |       933.79 |          925.97 |             0.197  |      37.41   |        0.00948 |

## 2. Uncertainty Intervals: MAPIE CQR vs. Liquid Native [p10, p90]

| method                             |   nominal_coverage |   empirical_coverage_all |   mean_width_min_all |   empirical_coverage_surge_d10 |   mean_width_min_surge_d10 |
|:-----------------------------------|-------------------:|-------------------------:|---------------------:|-------------------------------:|---------------------------:|
| MAPIE_CQR (mapie_v1_CQR)           |                0.9 |                   0.9071 |              1053.36 |                         0.9425 |                    1170.07 |
| Native_p10_p90 (Liquid_d1_2B_Open) |                0.8 |                   0.0651 |               762.47 |                         0.069  |                     752.98 |
| Native_p10_p90 (Liquid_d1_2_Ultra) |                0.8 |                   0.0651 |               762.47 |                         0.069  |                     752.98 |

## 3. AA-Symmetry Invariance & Cross-Question Batch Drift

| model_id                   | mechanism                      |   n_visits_audited |   aa_symmetry_score_0_100 |   noul_negation_flip_rate |   choice_reversal_flip_rate |   json_key_shuffle_flip_rate |   repeat_call_nondeterminism_rate |   mean_abs_dp_negation |   mean_abs_dp_choice_reversal |   mean_abs_dp_key_shuffle |   max_cross_question_batch_drift |   mean_cross_question_batch_drift |
|:---------------------------|:-------------------------------|-------------------:|--------------------------:|--------------------------:|----------------------------:|-----------------------------:|----------------------------------:|-----------------------:|------------------------------:|--------------------------:|---------------------------------:|----------------------------------:|
| jev-1.14.0                 | proprietary_system1            |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| openjev-diffusiongemma-26b | discrete_diffusion_canvas      |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| openjev-qwen3-4b           | pointer_head_order_invariant   |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| liquid-d1.2-ultra          | lfm_omnimodal_decision         |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| liquid-d1-2b               | lfm3_vl_2b_edge                |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| perplexity-decider-v1.3    | marker_head_27b                |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| baseten-mammoth-27b        | qwen35_27b_abstention_symmetry |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| cloudflare-clef-flash      | joint_schema_head_brier_rl     |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| verdict-1.4-151m           | modernbert_151m_cpu            |                 80 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |

## 4. 2-Stage Tiered Edge-to-Frontier Cascade

```json
{
  "stage1_model": "verdict-1.4-151m",
  "stage2_model": "perplexity-decider-v1.3",
  "thresholds": [
    0.25,
    0.75
  ],
  "escalation_rate": 0.1984,
  "mean_expected_latency_ms": 37.41,
  "latency_savings_vs_stage2_pct": 68.29,
  "estimated_cost_usd_per_10k": 0.00948,
  "cost_savings_vs_stage2_pct": 64.08
}
```

## 5. Formal Statistical Hypothesis Tests (DeLong Non-Nested, LRT/Wald Nested, Modified DM)

```json
{
  "non_nested_delong_OpenJev4B_vs_LogGammaGLM": {
    "auc_a": 0.6255,
    "auc_b": 0.5,
    "diff_b_minus_a": -0.1255,
    "z_stat": -9.1838,
    "p_value": 0.0
  },
  "non_nested_delong_OpenJev4B_vs_Jev114": {
    "auc_a": 0.5,
    "auc_b": 0.5,
    "diff_b_minus_a": 0.0,
    "z_stat": 0.0,
    "p_value": 1.0
  },
  "nested_LRT_Wald_OpenJev4B_added_to_HybridBase": {
    "ll_base": -1055.027,
    "ll_full": -1055.027,
    "lrt_chi2_df1": 0.0,
    "lrt_p_value": 1.0,
    "added_marker_coef": 0.0,
    "wald_z": 0.0,
    "wald_p_value": 1.0
  },
  "modified_DM_MSE_all_AR1_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 459367.6697,
    "dm_hln_stat": 31.646,
    "p_value": 0.0
  },
  "modified_DM_MSE_all_LogGammaGLM_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": -2150.9407,
    "dm_hln_stat": -0.8925,
    "p_value": 0.372246
  }
}
```

## 6. TRIPOD+AI Subgroup Fairness & Clinical Safety

| model                    | axis                | subgroup       |    n |   prevalence_gt4h |   auroc |   ece_15bin |   aa_decision_score |   fnr_gt4h |   high_conf_error_rate |
|:-------------------------|:--------------------|:---------------|-----:|------------------:|--------:|------------:|--------------------:|-----------:|-----------------------:|
| Log_Gamma_GLM            | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.65   |      0.1604 |               65.1  |     0      |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.5143 |      0.0646 |               63.12 |     0.2982 |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.5353 |      0.1078 |               61.9  |     0.8478 |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.5216 |      0.0546 |               78.04 |     1      |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.45   |      0.0702 |               86.85 |     1      |                 0.069  |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.5391 |      0.0926 |               72.53 |     0.8505 |                 0      |
| Log_Gamma_GLM            | Sex                 | F              |  879 |            0.4414 |  0.634  |      0.0493 |               68.13 |     0.7706 |                 0.0023 |
| Log_Gamma_GLM            | Sex                 | M              |  779 |            0.4339 |  0.6161 |      0.0588 |               67.04 |     0.7633 |                 0      |
| Log_Gamma_GLM            | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.5826 |      0.0305 |               66.73 |     0.1494 |                 0      |
| Log_Gamma_GLM            | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.6688 |      0.1368 |               61.53 |     0.96   |                 0      |
| Log_Gamma_GLM            | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.6039 |      0.052  |               68.02 |     0.9324 |                 0.0015 |
| Log_Gamma_GLM            | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.6334 |      0.0908 |               65.23 |     0.7535 |                 0.0017 |
| Log_Gamma_GLM            | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.5929 |      0.0867 |               73.31 |     0.8182 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.5    |      0.2437 |               62.46 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.5    |      0.1797 |               67.58 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.5    |      0.2752 |               59.94 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.5    |      0.5492 |               38.04 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.5    |      0.6613 |               29.08 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.5    |      0.474  |               44.05 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | F              |  879 |            0.4414 |  0.5    |      0.3578 |               53.34 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | M              |  779 |            0.4339 |  0.5    |      0.3654 |               52.74 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.5    |      0.2159 |               64.68 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.5    |      0.2992 |               58.02 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.5    |      0.3922 |               50.59 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.5    |      0.3099 |               57.17 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.5    |      0.4843 |               43.23 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.5    |      0.2437 |               62.46 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.5    |      0.1797 |               67.58 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.5    |      0.2752 |               59.94 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.5    |      0.5492 |               38.04 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.5    |      0.6613 |               29.08 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.5    |      0.474  |               44.05 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | F              |  879 |            0.4414 |  0.5    |      0.3578 |               53.34 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | M              |  779 |            0.4339 |  0.5    |      0.3654 |               52.74 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.5    |      0.2159 |               64.68 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.5    |      0.2992 |               58.02 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.5    |      0.3922 |               50.59 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.5    |      0.3099 |               57.17 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.5    |      0.4843 |               43.23 |     0      |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.5625 |      0.0814 |               62.81 |     0.4    |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.641  |      0.0822 |               70.02 |     0.1842 |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.5909 |      0.1043 |               63.03 |     0.843  |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.5601 |      0.0108 |               78.19 |     1      |                 0.0065 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.34   |      0.11   |               86.43 |     1      |                 0.069  |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.6228 |      0.0488 |               73.21 |     0.9813 |                 0      |
| Hybrid_Sys1_CQR_MDP      | Sex                 | F              |  879 |            0.4414 |  0.6815 |      0.076  |               68.99 |     0.7809 |                 0.0023 |
| Hybrid_Sys1_CQR_MDP      | Sex                 | M              |  779 |            0.4339 |  0.6759 |      0.0656 |               69.12 |     0.7604 |                 0.0026 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.625  |      0.0977 |               66.59 |     0.4545 |                 0      |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.7296 |      0.1385 |               67.21 |     0.8    |                 0      |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.6705 |      0.0659 |               69.6  |     0.8592 |                 0.003  |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.6625 |      0.0886 |               66.84 |     0.7378 |                 0.0026 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.6496 |      0.0592 |               74.34 |     0.8961 |                 0.002  |

## 7. Track B Real-Time Operational Wait-Time Heuristics (RA, 95P, ES, LES, HOL, QLs, Q-Lasso)

| model                          |   mae_wait_min |   rmse_wait_min |   mse_wait_min2 |   mae_surge_wait_min |   bias_min |
|:-------------------------------|---------------:|----------------:|----------------:|---------------------:|-----------:|
| Q_Lasso (Ang_MSOM_2016)        |          35.5  |           70.87 |         5023.21 |               110.31 |       1.97 |
| Queue_Length_Fluid (QLs)       |          48.72 |          100.8  |        10161.5  |               206.53 |      14.73 |
| Head_of_Line (HOL)             |          65.93 |          126.47 |        15994.2  |               227.73 |      20.79 |
| Exponential_Smoothing_0.3 (ES) |          57.67 |          130.55 |        17042.2  |               214.84 |     -19.73 |
| Rolling_Average_3h (RA)        |          62.41 |          134.66 |        18134.2  |               211.07 |     -21.68 |
| Last_to_Enter_Service (LES)    |          59.58 |          134.77 |        18162    |               220.72 |     -20.09 |
| Percentile_95_3h (95P_HK)      |          75.81 |          147.49 |        21754.6  |               220.37 |      14.81 |

## 8. Track B Analytical Queueing (Erlang-C / Erlang-A / Erlang-R) & Multivariate VAR / TSFMs

```json
{
  "analytical_queueing_erlang_c_a_r": {
    "empirical_train_rates": {
      "lambda_per_hour": 12.318,
      "mu_per_hour_per_bed": 0.486,
      "estimated_patience_min": 588.2,
      "empirical_lwbs_rate": 0.0965,
      "empirical_mean_wait_min": 56.74
    },
    "erlang_c_normal_load": {
      "rho": 0.9052,
      "stable": true,
      "p_wait": 0.5065,
      "wq_min": 23.55,
      "w_total_min": 147.01
    },
    "erlang_c_surge_1.6x": {
      "rho": 1.4483,
      "stable": false,
      "p_wait": 1.0,
      "wq_min": Infinity,
      "w_total_min": Infinity
    },
    "erlang_a_normal_load": {
      "offered_rho": 0.9052,
      "p_wait": 0.4194,
      "p_abandon_lwbs": 0.0185,
      "lq_mean_queue": 2.231,
      "asa_wait_min": 10.87,
      "expected_system_time_all_arrivals_min": 132.04,
      "expected_total_los_served_min": 134.32,
      "unconditional_wait_plus_service_min": 134.32
    },
    "erlang_a_surge_1.6x": {
      "offered_rho": 1.4483,
      "p_wait": 1.0,
      "p_abandon_lwbs": 0.3095,
      "lq_mean_queue": 59.808,
      "asa_wait_min": 182.07,
      "expected_system_time_all_arrivals_min": 267.31,
      "expected_total_los_served_min": 305.52,
      "unconditional_wait_plus_service_min": 305.52
    },
    "erlang_r_diurnal_mol": {
      "p_reenter": 0.4,
      "mu_per_hour": 0.8748370201892091,
      "delta_per_hour": 0.9,
      "qos_beta": 1.0,
      "peak_offered_load_R1": 31.89,
      "trough_offered_load_R1": 15.05,
      "mean_content_lab_load_R2": 9.12,
      "peak_qed_staffing_s": 38,
      "trough_qed_staffing_s": 19,
      "hourly_R1": [
        19.61,
        17.79,
        16.38,
        15.43,
        15.05,
        15.22,
        15.96,
        17.22,
        18.9,
        20.89,
        23.06,
        25.26,
        27.32,
        29.15,
        30.55,
        31.51,
        31.89,
        31.72,
        30.97,
        29.71,
        28.04,
        26.04,
        23.88,
        21.68
      ],
      "hourly_qed_staffing": [
        25,
        23,
        21,
        20,
        19,
        20,
        20,
        22,
        24,
        26,
        28,
        31,
        33,
        35,
        37,
        38,
        38,
        38,
        37,
        36,
        34,
        32,
        29,
        27
      ]
    }
  },
  "multivariate_var_and_tsfm_track_b": {
    "n_test_hours": 217,
    "var_multivariate": {
      "selected_lag_order_aic": 5,
      "mae_wait_min": 15.0,
      "rmse_wait_min": 29.97
    },
    "timesfm_3_0": {
      "implementation_mode": "fallback",
      "mae_wait_min": 13.2,
      "rmse_wait_min": 29.24,
      "p10_p90_empirical_coverage": 0.9263,
      "p10_p90_mean_width_min": 53.81
    },
    "chronos_2": {
      "implementation_mode": "fallback",
      "mae_wait_min": 15.0,
      "rmse_wait_min": 29.97,
      "p10_p90_empirical_coverage": 0.8618,
      "p10_p90_mean_width_min": 42.85
    }
  }
}
```