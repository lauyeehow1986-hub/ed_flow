# Unified TRIPOD+AI & System-1 Decision Index ED Patient Flow Report (v3.2)

- **Test Cohort:** 15321 ED visits (`>4h` prevalence: 38.53%) | **Total Models Evaluated:** 32

## 1. Unified Track A Leaderboard (Traditional Clinical/Biostat + ML/Survival + 13 System-1 & Hybrid)

| model                             | paradigm                 | mode     | on_prem_phi_safe   |   auroc |   pr_auc |   f1_0.5 |   brier_raw |   brier_cal |   ece_raw |   ece_cal |   aa_decision_score |   all_pass_visit_acc |   mae_all |   rmse_all |   mae_normal |   mae_surge_d10 |   net_benefit_0.30 |   latency_ms |   cost_usd_10k |
|:----------------------------------|:-------------------------|:---------|:-------------------|--------:|---------:|---------:|------------:|------------:|----------:|----------:|--------------------:|---------------------:|----------:|-----------:|-------------:|----------------:|-------------------:|-------------:|---------------:|
| Hybrid_NoSys1_Base                | 10_HybridStack           | native   | True               |  0.7036 |   0.5738 |   0.4592 |      0.2106 |      0.2108 |    0.0382 |    0.0409 |               72.68 |             nan      |    192.85 |     401.8  |       191.1  |          209.05 |             0.1716 |       0      |        0       |
| Hybrid_Sys1_CQR_MDP               | 10_HybridStack           | native   | True               |  0.7034 |   0.5732 |   0.4604 |      0.2107 |      0.2109 |    0.0383 |    0.0406 |               72.54 |             nan      |    192.58 |     401.55 |       190.81 |          209.03 |             0.171  |       0.095  |        0       |
| CatBoost_NativeText               | 7_TabularML              | native   | True               |  0.7039 |   0.5735 |   0.351  |      0.2135 |      0.2124 |    0.0657 |    0.0556 |               72.01 |               0.3587 |    187.84 |     404.72 |       187.41 |          191.85 |             0.172  |       3.3346 |        0       |
| XGBoost_AFT                       | 6_SurvivalCompetingRisks | native   | True               |  0.6674 |   0.5321 |   0.3834 |      0.2186 |      0.2189 |    0.0294 |    0.0332 |               71.42 |             nan      |    181.73 |     424.75 |       181.16 |          187.02 |             0.1556 |       0.0488 |        0       |
| Clinical_ModernBERT_Control       | 8_ClinicalNLP            | fallback | True               |  0.6721 |   0.5363 |   0.311  |      0.2224 |      0.2197 |    0.071  |    0.0482 |               71.18 |             nan      |    191.6  |     407.41 |       190.87 |          198.44 |             0.1543 |       0.1235 |        0       |
| LightGBM_Gamma                    | 7_TabularML              | native   | True               |  0.6633 |   0.5286 |   0.3403 |      0.223  |      0.22   |    0.0636 |    0.0382 |               71.15 |               0.3341 |    188.17 |     412.45 |       187.54 |          194.01 |             0.1547 |       0.0885 |        0       |
| Spline_Gamma_GAM                  | 0_ClassicalBiostat       | native   | True               |  0.6508 |   0.519  |   0.2952 |      0.2255 |      0.2226 |    0.0654 |    0.0396 |               70.79 |             nan      |    193.66 |     411.18 |       192.91 |          200.61 |             0.1457 |       0.25   |        0       |
| Log_Gamma_GLM                     | 0_ClassicalBiostat       | native   | True               |  0.6527 |   0.5207 |   0.2659 |      0.2258 |      0.2229 |    0.0698 |    0.0428 |               70.72 |             nan      |    192.96 |     411.17 |       192.19 |          200.04 |             0.1492 |       0.25   |        0       |
| CoxianPhaseType_2Phase            | 3_MarkovPhaseType        | native   | True               |  0.6061 |   0.4545 |   0.2644 |      0.226  |      0.2265 |    0.0233 |    0.0221 |               70.5  |             nan      |    193.25 |     413.33 |       192.25 |          202.54 |             0.1482 |       0.0048 |        0       |
| DTMC_15min                        | 3_MarkovPhaseType        | native   | True               |  0.6061 |   0.4545 |   0.2644 |      0.2261 |      0.2267 |    0.0254 |    0.0195 |               70.49 |             nan      |    195.18 |     412.89 |       194.15 |          204.65 |             0.1482 |       0.0048 |        0       |
| CTMC_Expm                         | 3_MarkovPhaseType        | native   | True               |  0.6061 |   0.4545 |   0.2644 |      0.2262 |      0.2266 |    0.0295 |    0.0223 |               70.49 |             nan      |    195.18 |     412.89 |       194.15 |          204.65 |             0.1482 |       0.0048 |        0       |
| Hawkes_CrowdingSDE                | 5_PointProcessSDE        | native   | True               |  0.6147 |   0.4899 |   0.2644 |      0.2297 |      0.2268 |    0.066  |    0.037  |               70.48 |             nan      |    194.69 |     413.16 |       193.83 |          202.69 |             0.1482 |       0.0108 |        0       |
| ESI_5Level_TriageOnly             | 0_ClinicalScore          | native   | True               |  0.6061 |   0.4545 |   0.2499 |      0.2296 |      0.227  |    0.0623 |    0.0377 |               70.41 |             nan      |    194.76 |     412.84 |       193.74 |          204.28 |             0.1482 |       0.05   |        0       |
| CoxPH_Survival                    | 6_SurvivalCompetingRisks | native   | True               |  0.6532 |   0.5219 |   0.1607 |      0.2254 |      0.2237 |    0.0667 |    0.0506 |               70.24 |             nan      |    194.36 |     411.91 |       193.48 |          202.54 |             0.1496 |       0.0963 |        0       |
| FineGray_CompetingRisks           | 0_ClassicalBiostat       | native   | True               |  0.6298 |   0.4923 |   0.0579 |      0.229  |      0.2277 |    0.0599 |    0.045  |               69.5  |             nan      |    192.96 |     411.17 |       192.19 |          200.04 |             0.1425 |       0.25   |        0       |
| SimPy_DES_PM4Py                   | 4_QueueingDES            | native   | True               |  0.6117 |   0.463  |   0      |      0.2745 |      0.2304 |    0.2197 |    0.0564 |               69.21 |             nan      |    186.47 |     432.56 |       186.07 |          190.25 |             0.1482 |       0.0911 |        0       |
| DeepHit_CompetingRisks            | 6_SurvivalCompetingRisks | native   | True               |  0.6584 |   0.5251 |   0      |      0.2337 |      0.2315 |    0.0862 |    0.085  |               69.16 |             nan      |    192.62 |     414.97 |       191.7  |          201.14 |             0.1498 |       1.3461 |        0       |
| SARIMAX(1,0,1)(1,0,1,24)          | 1_TimeSeries             | native   | True               |  0.5245 |   0.4064 |   0      |      0.2412 |      0.2373 |    0.0684 |    0.0279 |               68.87 |             nan      |    191.01 |     434.07 |       190.39 |          196.76 |             0.1218 |       0.1369 |        0       |
| AR(1)                             | 1_TimeSeries             | native   | True               |  0.5163 |   0.3956 |   0      |      0.2414 |      0.2375 |    0.0685 |    0.028  |               68.86 |             nan      |    193.82 |     437.46 |       193.56 |          196.22 |             0.1218 |       0.0062 |        0       |
| PatchTST                          | 2_DeepForecasting        | fallback | True               |  0.5147 |   0.3943 |   0      |      0.2414 |      0.2375 |    0.0684 |    0.0279 |               68.86 |             nan      |    191.49 |     433.64 |       190.66 |          199.13 |             0.1218 |       0.0085 |        0       |
| NEWS2_RCP2017_Bedside             | 0_ClinicalScore          | native   | True               |  0.492  |   0.3793 |   0      |      0.2416 |      0.2376 |    0.0691 |    0.0271 |               68.86 |             nan      |    199.14 |     419.84 |       198.3  |          206.87 |             0.1218 |       0.05   |        0       |
| TemporalFusionTransformer         | 2_DeepForecasting        | fallback | True               |  0.5181 |   0.3971 |   0      |      0.2413 |      0.2374 |    0.0684 |    0.028  |               68.86 |             nan      |    191.67 |     435.22 |       191.03 |          197.63 |             0.1218 |       0.011  |        0       |
| OpenJev_DiffusionGemma_26B        | 9_System1DecisionModels  | mock     | True               |  0.634  |   0.4881 |   0.5834 |      0.2626 |      0.248  |    0.1912 |    0.1352 |               63.39 |               0.238  |    213.35 |     414.86 |       207.82 |          264.7  |             0.1218 |      94      |        0.02677 |
| Liquid_d1_2_Ultra                 | 9_System1DecisionModels  | mock     | False              |  0.6339 |   0.4881 |   0.5833 |      0.2607 |      0.248  |    0.1875 |    0.1351 |               63.38 |               0.2396 |    212.9  |     414.9  |       207.48 |          263.18 |             0.1218 |     135      |        0.14949 |
| Baseten_Mammoth_27B               | 9_System1DecisionModels  | mock     | True               |  0.6339 |   0.4882 |   0.5835 |      0.2622 |      0.2481 |    0.191  |    0.1347 |               63.37 |               0.2384 |    213.34 |     414.89 |       207.86 |          264.18 |             0.1218 |     112      |        0.05061 |
| Liquid_d1_2B_Open                 | 9_System1DecisionModels  | mock     | True               |  0.6342 |   0.4882 |   0.5835 |      0.263  |      0.2482 |    0.1927 |    0.1346 |               63.36 |               0.2377 |    213.56 |     414.87 |       208.05 |          264.76 |             0.1218 |      18.6    |        0.00712 |
| Tiered_Cascade_Verdict_to_Decider | 9_System1Cascade         | mock     | True               |  0.6348 |   0.4908 |   0.5834 |      0.2652 |      0.248  |    0.1965 |    0.1349 |               63.36 |               0.2368 |    214.07 |     414.83 |       208.43 |          266.42 |             0.1218 |     113.12   |        0.03538 |
| Perplexity_Decider_v1_3           | 9_System1DecisionModels  | mock     | True               |  0.6342 |   0.4883 |   0.5834 |      0.2638 |      0.2481 |    0.1942 |    0.1347 |               63.35 |               0.2368 |    213.75 |     414.86 |       208.19 |          265.38 |             0.1218 |     118      |        0.04016 |
| OpenJev_Qwen3_4B_Pointer          | 9_System1DecisionModels  | mock     | True               |  0.6341 |   0.4869 |   0.5834 |      0.2617 |      0.2481 |    0.1899 |    0.1347 |               63.35 |               0.2391 |    213.2  |     414.9  |       207.76 |          263.74 |             0.1218 |      28      |        0.01339 |
| Verdict_1.4_151M_CPU              | 9_System1DecisionModels  | mock     | True               |  0.6341 |   0.4869 |   0.5834 |      0.268  |      0.2481 |    0.202  |    0.1347 |               63.35 |               0.2227 |    214.78 |     414.84 |       209.02 |          268.28 |             0.1218 |      14      |        0.00167 |
| Jev_1.14_SystemOne                | 9_System1DecisionModels  | mock     | False              |  0.6342 |   0.4883 |   0.5835 |      0.2677 |      0.2483 |    0.2021 |    0.1341 |               63.34 |               0.2226 |    214.8  |     414.85 |       209.09 |          267.86 |             0.1218 |     145      |        0.14054 |
| Cloudflare_Clef_Flash_9B          | 9_System1DecisionModels  | mock     | True               |  0.634  |   0.4882 |   0.5834 |      0.2633 |      0.2483 |    0.1936 |    0.1343 |               63.33 |               0.2375 |    213.7  |     414.89 |       208.2  |          264.79 |             0.1218 |      68      |        0.12716 |

## 2. Uncertainty Intervals: MAPIE CQR vs. Liquid Native [p10, p90]

| method                             |   nominal_coverage |   empirical_coverage_all |   mean_width_min_all |   empirical_coverage_surge_d10 |   mean_width_min_surge_d10 |
|:-----------------------------------|-------------------:|-------------------------:|---------------------:|-------------------------------:|---------------------------:|
| MAPIE_CQR (mapie_v1_CQR)           |                0.9 |                   0.8795 |               678.65 |                         0.8557 |                     709.01 |
| Native_p10_p90 (Liquid_d1_2B_Open) |                0.8 |                   0.4402 |               306.24 |                         0.3329 |                     381.27 |
| Native_p10_p90 (Liquid_d1_2_Ultra) |                0.8 |                   0.4418 |               304.6  |                         0.3389 |                     378.67 |

## 3. AA-Symmetry Invariance & Cross-Question Batch Drift

| model_id                   | mechanism                      |   n_visits_audited |   aa_symmetry_score_0_100 |   noul_negation_flip_rate |   choice_reversal_flip_rate |   json_key_shuffle_flip_rate |   repeat_call_nondeterminism_rate |   mean_abs_dp_negation |   mean_abs_dp_choice_reversal |   mean_abs_dp_key_shuffle |   max_cross_question_batch_drift |   mean_cross_question_batch_drift |
|:---------------------------|:-------------------------------|-------------------:|--------------------------:|--------------------------:|----------------------------:|-----------------------------:|----------------------------------:|-----------------------:|------------------------------:|--------------------------:|---------------------------------:|----------------------------------:|
| jev-1.14.0                 | proprietary_system1            |                 80 |                     98.75 |                    0.0125 |                      0.025  |                            0 |                                 0 |                0.01131 |                       0.00519 |                   0.00778 |                          0.00213 |                           0.00092 |
| openjev-diffusiongemma-26b | discrete_diffusion_canvas      |                 80 |                     99.58 |                    0      |                      0.0125 |                            0 |                                 0 |                0.00471 |                       0.00271 |                   0.00402 |                          0.00374 |                           0.00164 |
| openjev-qwen3-4b           | pointer_head_order_invariant   |                 80 |                     99.17 |                    0      |                      0.025  |                            0 |                                 0 |                0.00104 |                       0.00055 |                   0.0004  |                          0       |                           0       |
| liquid-d1.2-ultra          | lfm_omnimodal_decision         |                 80 |                    100    |                    0      |                      0      |                            0 |                                 0 |                0.00156 |                       0.00064 |                   0.00094 |                          0.00096 |                           0.00043 |
| liquid-d1-2b               | lfm3_vl_2b_edge                |                 80 |                     99.58 |                    0      |                      0.0125 |                            0 |                                 0 |                0.00302 |                       0.0013  |                   0.00208 |                          0.00131 |                           0.00063 |
| perplexity-decider-v1.3    | marker_head_27b                |                 80 |                    100    |                    0      |                      0      |                            0 |                                 0 |                0.0007  |                       0.0004  |                   3e-05   |                          0.00054 |                           0.00024 |
| baseten-mammoth-27b        | qwen35_27b_abstention_symmetry |                 80 |                    100    |                    0      |                      0      |                            0 |                                 0 |                0.00081 |                       0.00032 |                   0.00038 |                          0.00074 |                           0.0003  |
| cloudflare-clef-flash      | joint_schema_head_brier_rl     |                 80 |                    100    |                    0      |                      0      |                            0 |                                 0 |                0.00711 |                       0.00351 |                   6e-05   |                          0.00574 |                           0.00254 |
| verdict-1.4-151m           | modernbert_151m_cpu            |                 80 |                     98.75 |                    0.0125 |                      0.025  |                            0 |                                 0 |                0.00853 |                       0.00476 |                   0.00576 |                          0       |                           0       |

## 4. 2-Stage Tiered Edge-to-Frontier Cascade

```json
{
  "stage1_model": "verdict-1.4-151m",
  "stage2_model": "perplexity-decider-v1.3",
  "thresholds": [
    0.25,
    0.75
  ],
  "escalation_rate": 0.84,
  "mean_expected_latency_ms": 113.12,
  "latency_savings_vs_stage2_pct": 4.14,
  "estimated_cost_usd_per_10k": 0.03538,
  "cost_savings_vs_stage2_pct": -34.01
}
```

## 5. Formal Statistical Hypothesis Tests (DeLong Non-Nested, LRT/Wald Nested, Modified DM)

```json
{
  "non_nested_delong_OpenJev4B_vs_LogGammaGLM": {
    "auc_a": 0.6527,
    "auc_b": 0.6341,
    "diff_b_minus_a": -0.0186,
    "z_stat": -4.1683,
    "p_value": 3.1e-05
  },
  "non_nested_delong_OpenJev4B_vs_Jev114": {
    "auc_a": 0.6342,
    "auc_b": 0.6341,
    "diff_b_minus_a": -0.0001,
    "z_stat": -0.3661,
    "p_value": 0.714274
  },
  "nested_LRT_Wald_OpenJev4B_added_to_HybridBase": {
    "ll_base": -9289.699,
    "ll_full": -9289.323,
    "lrt_chi2_df1": 0.7512,
    "lrt_p_value": 0.386104,
    "added_marker_coef": 0.1322,
    "wald_z": 0.8666,
    "wald_p_value": 0.386173
  },
  "modified_DM_MSE_all_AR1_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 30130.828,
    "dm_hln_stat": 20.2007,
    "p_value": 0.0
  },
  "modified_DM_MSE_all_LogGammaGLM_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 7819.44,
    "dm_hln_stat": 9.6524,
    "p_value": 0.0
  }
}
```

## 6. TRIPOD+AI Subgroup Fairness & Clinical Safety

| model                    | axis                | subgroup       |     n |   prevalence_gt4h |   auroc |   ece_15bin |   aa_decision_score |   fnr_gt4h |   high_conf_error_rate |
|:-------------------------|:--------------------|:---------------|------:|------------------:|--------:|------------:|--------------------:|-----------:|-----------------------:|
| Log_Gamma_GLM            | ESI_Acuity          | ESI_1          |   122 |            0.5738 |  0.4959 |      0.1531 |               65.04 |     0      |                 0.0492 |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_2          |  1547 |            0.6018 |  0.5647 |      0.0703 |               65.66 |     0.4232 |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_3          |  5226 |            0.4719 |  0.586  |      0.1179 |               64.16 |     0.9181 |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_4          |  2779 |            0.2119 |  0.5754 |      0.0168 |               81.29 |     0.9966 |                 0.0954 |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_5          |   303 |            0.1749 |  0.6116 |      0.054  |               84.03 |     1      |                 0.1518 |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_MISSING    |  5344 |            0.3357 |  0.6018 |      0.0305 |               72.5  |     0.8913 |                 0      |
| Log_Gamma_GLM            | Sex                 | F              |  8112 |            0.3865 |  0.6456 |      0.041  |               70.72 |     0.8332 |                 0.0195 |
| Log_Gamma_GLM            | Sex                 | M              |  7209 |            0.384  |  0.6602 |      0.046  |               70.73 |     0.8255 |                 0.0221 |
| Log_Gamma_GLM            | Arrival_Transport   | AMBULANCE      |  2699 |            0.5606 |  0.5633 |      0.0654 |               64.49 |     0.4931 |                 0.0037 |
| Log_Gamma_GLM            | Arrival_Transport   | UNKNOWN        |   454 |            0.3811 |  0.6371 |      0.0674 |               72.04 |     0.7977 |                 0      |
| Log_Gamma_GLM            | Arrival_Transport   | WALK IN        | 12168 |            0.3466 |  0.6332 |      0.0428 |               72.06 |     0.9516 |                 0.0252 |
| Log_Gamma_GLM            | Vitals_Completeness | CompleteVitals |  8669 |            0.429  |  0.6795 |      0.0864 |               68.84 |     0.8045 |                 0.0291 |
| Log_Gamma_GLM            | Vitals_Completeness | MissingVitals  |  6652 |            0.3283 |  0.6242 |      0.0285 |               73.19 |     0.8723 |                 0.0098 |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_1          |   122 |            0.5738 |  0.4915 |      0.027  |               66.36 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_2          |  1547 |            0.6018 |  0.4887 |      0.0666 |               68.1  |     0.0086 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_3          |  5226 |            0.4719 |  0.5487 |      0.0565 |               62.23 |     0.0397 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_4          |  2779 |            0.2119 |  0.5575 |      0.2669 |               73.48 |     0.7708 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_5          |   303 |            0.1749 |  0.6211 |      0.2633 |               80.88 |     0.9623 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_MISSING    |  5344 |            0.3357 |  0.5748 |      0.1868 |               56.76 |     0.0507 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | F              |  8112 |            0.3865 |  0.6264 |      0.135  |               62.91 |     0.11   |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | M              |  7209 |            0.384  |  0.6427 |      0.1343 |               63.86 |     0.129  |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | AMBULANCE      |  2699 |            0.5606 |  0.533  |      0.0318 |               66.24 |     0.076  |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | UNKNOWN        |   454 |            0.3811 |  0.6519 |      0.1553 |               60.27 |     0.0925 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | WALK IN        | 12168 |            0.3466 |  0.6294 |      0.1685 |               62.83 |     0.1354 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | CompleteVitals |  8669 |            0.429  |  0.6582 |      0.0954 |               67.19 |     0.1406 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | MissingVitals  |  6652 |            0.3283 |  0.5957 |      0.1923 |               58.36 |     0.082  |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_1          |   122 |            0.5738 |  0.4926 |      0.0362 |               66.34 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_2          |  1547 |            0.6018 |  0.4889 |      0.0677 |               68.1  |     0.0086 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_3          |  5226 |            0.4719 |  0.5486 |      0.0573 |               62.22 |     0.0401 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_4          |  2779 |            0.2119 |  0.5573 |      0.2655 |               73.64 |     0.7793 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_5          |   303 |            0.1749 |  0.6208 |      0.2602 |               80.96 |     0.9623 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_MISSING    |  5344 |            0.3357 |  0.5744 |      0.1873 |               56.75 |     0.0507 |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | F              |  8112 |            0.3865 |  0.626  |      0.1355 |               62.93 |     0.1107 |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | M              |  7209 |            0.384  |  0.6428 |      0.1347 |               63.89 |     0.1304 |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | AMBULANCE      |  2699 |            0.5606 |  0.5317 |      0.0327 |               66.24 |     0.076  |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | UNKNOWN        |   454 |            0.3811 |  0.652  |      0.159  |               60.28 |     0.0925 |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | WALK IN        | 12168 |            0.3466 |  0.6292 |      0.1687 |               62.86 |     0.1368 |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | CompleteVitals |  8669 |            0.429  |  0.6581 |      0.0949 |               67.24 |     0.142  |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | MissingVitals  |  6652 |            0.3283 |  0.5955 |      0.1927 |               58.36 |     0.0824 |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_1          |   122 |            0.5738 |  0.6313 |      0.0757 |               70    |     0.2286 |                 0.0082 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_2          |  1547 |            0.6018 |  0.6132 |      0.0472 |               68.44 |     0.247  |                 0.0142 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_3          |  5226 |            0.4719 |  0.6389 |      0.0621 |               67.44 |     0.6067 |                 0.0101 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_4          |  2779 |            0.2119 |  0.6405 |      0.0585 |               81.41 |     0.9881 |                 0.1565 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_5          |   303 |            0.1749 |  0.6703 |      0.0305 |               84.42 |     0.9811 |                 0.1287 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_MISSING    |  5344 |            0.3357 |  0.6751 |      0.0262 |               73.49 |     0.7336 |                 0.0204 |
| Hybrid_Sys1_CQR_MDP      | Sex                 | F              |  8112 |            0.3865 |  0.6963 |      0.0391 |               72.24 |     0.6303 |                 0.0419 |
| Hybrid_Sys1_CQR_MDP      | Sex                 | M              |  7209 |            0.384  |  0.7112 |      0.0427 |               72.88 |     0.6199 |                 0.0443 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | AMBULANCE      |  2699 |            0.5606 |  0.5869 |      0.0686 |               66.72 |     0.2611 |                 0.0174 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | UNKNOWN        |   454 |            0.3811 |  0.7149 |      0.0473 |               73.07 |     0.6127 |                 0.0176 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | WALK IN        | 12168 |            0.3466 |  0.6994 |      0.0367 |               73.81 |     0.7567 |                 0.0496 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | CompleteVitals |  8669 |            0.429  |  0.7068 |      0.0599 |               71.25 |     0.5655 |                 0.0508 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | MissingVitals  |  6652 |            0.3283 |  0.6846 |      0.0232 |               74.22 |     0.7276 |                 0.0329 |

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