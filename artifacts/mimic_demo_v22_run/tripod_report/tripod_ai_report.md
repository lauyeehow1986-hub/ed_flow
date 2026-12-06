# Unified TRIPOD+AI & System-1 Decision Index ED Patient Flow Report (v3.2)

- **Test Cohort:** 41 ED visits (`>4h` prevalence: 87.80%) | **Total Models Evaluated:** 32

## 1. Unified Track A Leaderboard (Traditional Clinical/Biostat + ML/Survival + 13 System-1 & Hybrid)

| model                             | paradigm                 | mode     | on_prem_phi_safe   |   auroc |   pr_auc |   f1_0.5 |   brier_raw |   brier_cal |   ece_raw |   ece_cal |   aa_decision_score |   all_pass_visit_acc |   mae_all |   rmse_all |   mae_normal |   mae_surge_d10 |   net_benefit_0.30 |   latency_ms |   cost_usd_10k |
|:----------------------------------|:-------------------------|:---------|:-------------------|--------:|---------:|---------:|------------:|------------:|----------:|----------:|--------------------:|---------------------:|----------:|-----------:|-------------:|----------------:|-------------------:|-------------:|---------------:|
| Jev_1.14_SystemOne                | 9_System1DecisionModels  | mock     | False              |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |     145      |        0.13729 |
| Cloudflare_Clef_Flash_9B          | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |      68      |        0.12421 |
| Baseten_Mammoth_27B               | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |     112      |        0.04951 |
| Perplexity_Decider_v1_3           | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |     118      |        0.03923 |
| Liquid_d1_2B_Open                 | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |      18.6    |        0.00697 |
| Liquid_d1_2_Ultra                 | 9_System1DecisionModels  | mock     | False              |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |     135      |        0.14629 |
| OpenJev_Qwen3_4B_Pointer          | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |      28      |        0.01308 |
| Tiered_Cascade_Verdict_to_Decider | 9_System1Cascade         | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |      19.76   |        0.00355 |
| Verdict_1.4_151M_CPU              | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |      14      |        0.00163 |
| OpenJev_DiffusionGemma_26B        | 9_System1DecisionModels  | mock     | True               |  0.5    |   0.878  |   0.9351 |      0.122  |      0.1133 |    0.122  |    0.0788 |               88.24 |               0.4634 |    742.78 |     777.38 |       735.25 |         1044    |             0.8258 |      94      |        0.02615 |
| TemporalFusionTransformer         | 2_DeepForecasting        | fallback | True               |  0.5444 |   0.889  |   0.9351 |      0.1265 |      0.1242 |    0.1405 |    0.1413 |               87.69 |             nan      |    935.69 |     973.67 |       926.98 |         1284    |             0.8258 |      22.9648 |        0       |
| PatchTST                          | 2_DeepForecasting        | fallback | True               |  0.5528 |   0.8917 |   0.9351 |      0.1268 |      0.1249 |    0.1415 |    0.1346 |               87.66 |             nan      |    937.26 |     974.75 |       928.59 |         1284    |             0.8258 |      21.9186 |        0       |
| CTMC_Expm                         | 3_MarkovPhaseType        | native   | True               |  0.4667 |   0.8673 |   0.9351 |      0.1432 |      0.126  |    0.1859 |    0.13   |               87.6  |             nan      |    208.85 |     273.83 |       204.48 |          383.86 |             0.8258 |       4.2192 |        0       |
| CoxianPhaseType_2Phase            | 3_MarkovPhaseType        | native   | True               |  0.4667 |   0.8673 |   0.9351 |      0.1362 |      0.1261 |    0.1655 |    0.1303 |               87.6  |             nan      |    208.04 |     273.52 |       203.73 |          380.41 |             0.8258 |       4.2192 |        0       |
| DTMC_15min                        | 3_MarkovPhaseType        | native   | True               |  0.4667 |   0.8673 |   0.9351 |      0.144  |      0.1262 |    0.1878 |    0.1302 |               87.59 |             nan      |    208.85 |     273.83 |       204.48 |          383.86 |             0.8258 |       4.2192 |        0       |
| NEWS2_RCP2017_Bedside             | 0_ClinicalScore          | native   | True               |  0.3194 |   0.8324 |   0.9351 |      0.1275 |      0.1285 |    0.1315 |    0.1354 |               87.48 |             nan      |    195.1  |     268.52 |       190.6  |          375.03 |             0.8258 |       0.05   |        0       |
| ESI_5Level_TriageOnly             | 0_ClinicalScore          | native   | True               |  0.4833 |   0.8749 |   0.9351 |      0.1282 |      0.1299 |    0.1372 |    0.1439 |               87.41 |             nan      |    203.38 |     270.5  |       198.97 |          379.94 |             0.8258 |       0.05   |        0       |
| DeepHit_CompetingRisks            | 6_SurvivalCompetingRisks | native   | True               |  0.5167 |   0.8798 |   0.9351 |      0.1276 |      0.1318 |    0.1593 |    0.1576 |               87.31 |             nan      |    596.38 |     654.89 |       584.24 |         1082.18 |             0.8258 |     818.348  |        0       |
| AR(1)                             | 1_TimeSeries             | native   | True               |  0.2667 |   0.8542 |   0.9351 |      0.1322 |      0.1318 |    0.1375 |    0.1357 |               87.31 |             nan      |    730.23 |     782.57 |       724.84 |          946.2  |             0.8258 |      10.1784 |        0       |
| SARIMAX(1,0,1)(1,0,1,24)          | 1_TimeSeries             | native   | True               |  0.4444 |   0.8961 |   0.9351 |      0.1348 |      0.138  |    0.1378 |    0.1508 |               87    |             nan      |    752.93 |     806    |       747.21 |          981.87 |             0.8258 |     157.813  |        0       |
| Clinical_ModernBERT_Control       | 8_ClinicalNLP            | fallback | True               |  0.4222 |   0.8366 |   0.9189 |      0.1264 |      0.1231 |    0.1841 |    0.1346 |               86.53 |             nan      |    200.25 |     271.81 |       195.58 |          387.09 |             0.8258 |       4.4824 |        0       |
| Hawkes_CrowdingSDE                | 5_PointProcessSDE        | native   | True               |  0.7389 |   0.953  |   0.9067 |      0.1241 |      0.152  |    0.1928 |    0.25   |               83.86 |             nan      |    186.85 |     258.2  |       184.15 |          294.77 |             0.8258 |      15.3186 |        0       |
| SimPy_DES_PM4Py                   | 4_QueueingDES            | native   | True               |  0.4389 |   0.8648 |   0.9067 |      0.1299 |      0.1529 |    0.1061 |    0.1814 |               83.82 |             nan      |   6681.36 |    7181.8  |      6596.42 |        10079.3  |             0.8258 |     227.989  |        0       |
| FineGray_CompetingRisks           | 0_ClassicalBiostat       | native   | True               |  0.5056 |   0.9037 |   0.8919 |      0.1424 |      0.1447 |    0.1401 |    0.1535 |               83.01 |             nan      |    279.81 |     468.96 |       279.81 |          279.91 |             0.8258 |       0.25   |        0       |
| XGBoost_AFT                       | 6_SurvivalCompetingRisks | native   | True               |  0.75   |   0.9581 |   0.8824 |      0.1711 |      0.1727 |    0.2265 |    0.2359 |               81.61 |             nan      |    270.54 |     358.1  |       270.04 |          290.47 |             0.7526 |      79.7177 |        0       |
| Spline_Gamma_GAM                  | 0_ClassicalBiostat       | native   | True               |  0.5722 |   0.9217 |   0.8732 |      0.1753 |      0.1708 |    0.2262 |    0.1971 |               80.49 |             nan      |    330.96 |     464.97 |       331.56 |          307.1  |             0.7526 |       0.25   |        0       |
| Log_Gamma_GLM                     | 0_ClassicalBiostat       | native   | True               |  0.5333 |   0.9019 |   0.8611 |      0.1731 |      0.1748 |    0.2018 |    0.2304 |               79.07 |             nan      |    279.81 |     468.96 |       279.81 |          279.91 |             0.777  |       0.25   |        0       |
| CoxPH_Survival                    | 6_SurvivalCompetingRisks | native   | True               |  0.5278 |   0.9026 |   0.8571 |      0.1782 |      0.1787 |    0.2222 |    0.2352 |               78.87 |             nan      |    253.05 |     371.57 |       251.72 |          306.04 |             0.7526 |       8.1538 |        0       |
| LightGBM_Gamma                    | 7_TabularML              | native   | True               |  0.4667 |   0.8819 |   0.8406 |      0.2052 |      0.1871 |    0.206  |    0.2243 |               77.23 |               0.3415 |    281.47 |     377.43 |       282.17 |          253.39 |             0.7526 |      60.7301 |        0       |
| Hybrid_NoSys1_Base                | 10_HybridStack           | native   | True               |  0.5722 |   0.9308 |   0.7879 |      0.2711 |      0.2767 |    0.282  |    0.307  |               69.09 |             nan      |    276.17 |     338.4  |       271.82 |          450.25 |             0.6167 |       0      |        0       |
| Hybrid_Sys1_CQR_MDP               | 10_HybridStack           | native   | True               |  0.55   |   0.9229 |   0.7097 |      0.3638 |      0.2729 |    0.4033 |    0.3745 |               64.4  |             nan      |    276.17 |     338.4  |       271.82 |          450.25 |             0.6167 |     170.06   |        0       |
| CatBoost_NativeText               | 7_TabularML              | native   | True               |  0.5278 |   0.8645 |   0.5556 |      0.4677 |      0.2837 |    0.5201 |    0.3913 |               56.55 |               0.2683 |    281.05 |     390.25 |       277.13 |          437.94 |             0.7247 |     785.521  |        0       |

## 2. Uncertainty Intervals: MAPIE CQR vs. Liquid Native [p10, p90]

| method                               |   nominal_coverage |   empirical_coverage_all |   mean_width_min_all |   empirical_coverage_surge_d10 |   mean_width_min_surge_d10 |
|:-------------------------------------|-------------------:|-------------------------:|---------------------:|-------------------------------:|---------------------------:|
| MAPIE_CQR (exact_split_CQR_fallback) |                0.9 |                   1      |              4343    |                              1 |                     4343   |
| Native_p10_p90 (Liquid_d1_2B_Open)   |                0.8 |                   0.1707 |               749.59 |                              0 |                      709.2 |
| Native_p10_p90 (Liquid_d1_2_Ultra)   |                0.8 |                   0.1707 |               749.59 |                              0 |                      709.2 |

## 3. AA-Symmetry Invariance & Cross-Question Batch Drift

| model_id                   | mechanism                      |   n_visits_audited |   aa_symmetry_score_0_100 |   noul_negation_flip_rate |   choice_reversal_flip_rate |   json_key_shuffle_flip_rate |   repeat_call_nondeterminism_rate |   mean_abs_dp_negation |   mean_abs_dp_choice_reversal |   mean_abs_dp_key_shuffle |   max_cross_question_batch_drift |   mean_cross_question_batch_drift |
|:---------------------------|:-------------------------------|-------------------:|--------------------------:|--------------------------:|----------------------------:|-----------------------------:|----------------------------------:|-----------------------:|------------------------------:|--------------------------:|---------------------------------:|----------------------------------:|
| jev-1.14.0                 | proprietary_system1            |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| openjev-diffusiongemma-26b | discrete_diffusion_canvas      |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| openjev-qwen3-4b           | pointer_head_order_invariant   |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| liquid-d1.2-ultra          | lfm_omnimodal_decision         |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| liquid-d1-2b               | lfm3_vl_2b_edge                |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| perplexity-decider-v1.3    | marker_head_27b                |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| baseten-mammoth-27b        | qwen35_27b_abstention_symmetry |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| cloudflare-clef-flash      | joint_schema_head_brier_rl     |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |
| verdict-1.4-151m           | modernbert_151m_cpu            |                 41 |                       100 |                         0 |                           0 |                            0 |                                 0 |                      0 |                             0 |                         0 |                                0 |                                 0 |

## 4. 2-Stage Tiered Edge-to-Frontier Cascade

```json
{
  "stage1_model": "verdict-1.4-151m",
  "stage2_model": "perplexity-decider-v1.3",
  "thresholds": [
    0.25,
    0.75
  ],
  "escalation_rate": 0.0488,
  "mean_expected_latency_ms": 19.76,
  "latency_savings_vs_stage2_pct": 83.26,
  "estimated_cost_usd_per_10k": 0.00355,
  "cost_savings_vs_stage2_pct": 86.57
}
```

## 5. Formal Statistical Hypothesis Tests (DeLong Non-Nested, LRT/Wald Nested, Modified DM)

```json
{
  "non_nested_delong_OpenJev4B_vs_LogGammaGLM": {
    "auc_a": 0.5333,
    "auc_b": 0.5,
    "diff_b_minus_a": -0.0333,
    "z_stat": -0.2172,
    "p_value": 0.828024
  },
  "non_nested_delong_OpenJev4B_vs_Jev114": {
    "auc_a": 0.5,
    "auc_b": 0.5,
    "diff_b_minus_a": 0.0,
    "z_stat": 0.0,
    "p_value": 1.0
  },
  "nested_LRT_Wald_OpenJev4B_added_to_HybridBase": {
    "ll_base": -15.074,
    "ll_full": -15.074,
    "lrt_chi2_df1": 0.0,
    "lrt_p_value": 1.0,
    "added_marker_coef": 0.0,
    "wald_z": 0.0,
    "wald_p_value": 1.0
  },
  "modified_DM_MSE_all_AR1_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 497894.3705,
    "dm_hln_stat": 6.8222,
    "p_value": 0.0
  },
  "modified_DM_MSE_all_LogGammaGLM_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 105405.5428,
    "dm_hln_stat": 1.0888,
    "p_value": 0.282752
  }
}
```

## 6. TRIPOD+AI Subgroup Fairness & Clinical Safety

| model                    | axis                | subgroup       |   n |   prevalence_gt4h |    auroc |   ece_15bin |   aa_decision_score |   fnr_gt4h |   high_conf_error_rate |
|:-------------------------|:--------------------|:---------------|----:|------------------:|---------:|------------:|--------------------:|-----------:|-----------------------:|
| Log_Gamma_GLM            | ESI_Acuity          | ESI_2          |  21 |            0.8571 |   0.4815 |      0.2161 |               83.16 |     0.0556 |                 0.0952 |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_3          |  15 |            0.9333 |   0.5714 |      0.2581 |               82.01 |     0.1429 |                 0      |
| Log_Gamma_GLM            | Sex                 | F              |  30 |            0.8333 |   0.464  |      0.277  |               72.46 |     0.2    |                 0.1    |
| Log_Gamma_GLM            | Sex                 | M              |  11 |            1      | nan      |      0.2067 |               97.08 |     0      |                 0      |
| Log_Gamma_GLM            | Arrival_Transport   | AMBULANCE      |  24 |            0.8333 |   0.6875 |      0.1424 |               80.29 |     0.1    |                 0.0417 |
| Log_Gamma_GLM            | Arrival_Transport   | WALK IN        |  16 |            0.9375 |   0.0667 |      0.3509 |               81.71 |     0.1333 |                 0.0625 |
| Log_Gamma_GLM            | Vitals_Completeness | CompleteVitals |  37 |            0.8919 |   0.4924 |      0.2245 |               83.06 |     0.0909 |                 0.0541 |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_2          |  21 |            0.8571 |   0.5    |      0.0579 |               86.57 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_3          |  15 |            0.9333 |   0.5    |      0.1341 |               92.66 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | F              |  30 |            0.8333 |   0.5    |      0.0341 |               84.66 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | M              |  11 |            1      | nan      |      0.2008 |               97.98 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | AMBULANCE      |  24 |            0.8333 |   0.5    |      0.0341 |               84.66 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | WALK IN        |  16 |            0.9375 |   0.5    |      0.1383 |               92.99 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | CompleteVitals |  37 |            0.8919 |   0.5    |      0.0927 |               89.34 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_2          |  21 |            0.8571 |   0.5    |      0.0579 |               86.57 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_3          |  15 |            0.9333 |   0.5    |      0.1341 |               92.66 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | F              |  30 |            0.8333 |   0.5    |      0.0341 |               84.66 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | M              |  11 |            1      | nan      |      0.2008 |               97.98 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | AMBULANCE      |  24 |            0.8333 |   0.5    |      0.0341 |               84.66 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | WALK IN        |  16 |            0.9375 |   0.5    |      0.1383 |               92.99 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | CompleteVitals |  37 |            0.8919 |   0.5    |      0.0927 |               89.34 |     0      |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_2          |  21 |            0.8571 |   0.7222 |      0.273  |               73.96 |     0.2778 |                 0.0952 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_3          |  15 |            0.9333 |   0.2143 |      0.5457 |               45.22 |     0.6429 |                 0.4    |
| Hybrid_Sys1_CQR_MDP      | Sex                 | F              |  30 |            0.8333 |   0.616  |      0.3655 |               66.87 |     0.32   |                 0.2    |
| Hybrid_Sys1_CQR_MDP      | Sex                 | M              |  11 |            1      | nan      |      0.5253 |               57.68 |     0.5455 |                 0.1818 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | AMBULANCE      |  24 |            0.8333 |   0.5813 |      0.3447 |               67.13 |     0.35   |                 0.125  |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | WALK IN        |  16 |            0.9375 |   0.4667 |      0.4502 |               58.18 |     0.4667 |                 0.3125 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | CompleteVitals |  37 |            0.8919 |   0.5682 |      0.3747 |               62.97 |     0.4242 |                 0.2162 |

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