# Unified TRIPOD+AI & System-1 Decision Index ED Patient Flow Report (v3.2)

- **Test Cohort:** 314 ED visits (`>4h` prevalence: 18.47%) | **Total Models Evaluated:** 32

## 1. Unified Track A Leaderboard (Traditional Clinical/Biostat + ML/Survival + 13 System-1 & Hybrid)

| model                             | paradigm                 | mode     | on_prem_phi_safe   |   auroc |   pr_auc |   f1_0.5 |   brier_raw |   brier_cal |   ece_raw |   ece_cal |   aa_decision_score |   all_pass_visit_acc |   mae_all |   rmse_all |   mae_normal |   mae_surge_d10 |   net_benefit_0.30 |   latency_ms |   cost_usd_10k |
|:----------------------------------|:-------------------------|:---------|:-------------------|--------:|---------:|---------:|------------:|------------:|----------:|----------:|--------------------:|---------------------:|----------:|-----------:|-------------:|----------------:|-------------------:|-------------:|---------------:|
| Hawkes_CrowdingSDE                | 5_PointProcessSDE        | native   | True               |  0.7785 |   0.4422 |   0.0952 |      0.1292 |      0.1296 |    0.0458 |    0.0518 |               84.44 |             nan      |     64.57 |      87.79 |        65.46 |           56.97 |             0.0264 |       1.6772 |        0       |
| CoxPH_Survival                    | 6_SurvivalCompetingRisks | native   | True               |  0.7485 |   0.408  |   0.1493 |      0.133  |      0.1325 |    0.0671 |    0.0469 |               84.3  |             nan      |     61.74 |      90.81 |        62    |           59.49 |             0.0214 |       1.7765 |        0       |
| Log_Gamma_GLM                     | 0_ClassicalBiostat       | native   | True               |  0.7459 |   0.3982 |   0.1714 |      0.1341 |      0.1335 |    0.0596 |    0.0516 |               84.09 |             nan      |     62.84 |      87.22 |        63.28 |           59.02 |             0.0255 |       0.25   |        0       |
| DTMC_15min                        | 3_MarkovPhaseType        | native   | True               |  0.7568 |   0.3407 |   0      |      0.1325 |      0.1344 |    0.0453 |    0.0666 |               84.04 |             nan      |     65.15 |      89.56 |        65.61 |           61.2  |             0.0041 |       0.7453 |        0       |
| CoxianPhaseType_2Phase            | 3_MarkovPhaseType        | native   | True               |  0.7568 |   0.3407 |   0.0923 |      0.1319 |      0.1335 |    0.047  |    0.0611 |               83.93 |             nan      |     65.06 |      89.55 |        65.52 |           61.13 |             0.0041 |       0.7453 |        0       |
| Hybrid_NoSys1_Base                | 10_HybridStack           | native   | True               |  0.7655 |   0.4083 |   0.1449 |      0.1336 |      0.1338 |    0.0511 |    0.0531 |               83.91 |             nan      |     64.43 |      86.74 |        65.28 |           57.17 |             0.0264 |       0      |        0       |
| ESI_5Level_TriageOnly             | 0_ClinicalScore          | native   | True               |  0.7568 |   0.3407 |   0.0923 |      0.1331 |      0.1339 |    0.0611 |    0.0673 |               83.91 |             nan      |     65.12 |      89.55 |        65.58 |           61.17 |             0.0041 |       0.05   |        0       |
| CTMC_Expm                         | 3_MarkovPhaseType        | native   | True               |  0.7568 |   0.3407 |   0.0923 |      0.1334 |      0.1344 |    0.0593 |    0.0668 |               83.89 |             nan      |     65.15 |      89.56 |        65.61 |           61.2  |             0.0041 |       0.7453 |        0       |
| SimPy_DES_PM4Py                   | 4_QueueingDES            | native   | True               |  0.7487 |   0.3531 |   0      |      0.1633 |      0.1392 |    0.1473 |    0.0519 |               83.8  |             nan      |     71.94 |     108    |        71.66 |           74.26 |             0.0041 |      31.216  |        0       |
| DeepHit_CompetingRisks            | 6_SurvivalCompetingRisks | native   | True               |  0.7629 |   0.4525 |   0      |      0.1402 |      0.1406 |    0.0635 |    0.0727 |               83.74 |             nan      |     68.69 |      91.34 |        69.16 |           64.7  |             0.005  |     108.199  |        0       |
| CatBoost_NativeText               | 7_TabularML              | native   | True               |  0.7471 |   0.3926 |   0.2683 |      0.1406 |      0.1361 |    0.0848 |    0.0583 |               83.64 |               0.2771 |     62.36 |      86.74 |        62.98 |           57.03 |             0.02   |     109.048  |        0       |
| LightGBM_Gamma                    | 7_TabularML              | native   | True               |  0.7322 |   0.3505 |   0.2338 |      0.1546 |      0.1396 |    0.1346 |    0.0592 |               83.62 |               0.2739 |     63.35 |      90.36 |        64.73 |           51.59 |             0.0214 |      35.4876 |        0       |
| Spline_Gamma_GAM                  | 0_ClassicalBiostat       | native   | True               |  0.7284 |   0.4215 |   0.1867 |      0.1353 |      0.1342 |    0.0715 |    0.0611 |               83.58 |             nan      |     65.24 |      89.03 |        66.04 |           58.43 |             0.02   |       0.25   |        0       |
| FineGray_CompetingRisks           | 0_ClassicalBiostat       | native   | True               |  0.6496 |   0.2719 |   0      |      0.1445 |      0.1449 |    0.0114 |    0.0313 |               83.52 |             nan      |     62.84 |      87.22 |        63.28 |           59.02 |             0.0068 |       0.25   |        0       |
| NEWS2_RCP2017_Bedside             | 0_ClinicalScore          | native   | True               |  0.6652 |   0.2689 |   0      |      0.1457 |      0.1455 |    0.0532 |    0.051  |               83.49 |             nan      |     71.37 |      97.28 |        72.02 |           65.8  |             0.0014 |       0.05   |        0       |
| TemporalFusionTransformer         | 2_DeepForecasting        | fallback | True               |  0.5678 |   0.2359 |   0      |      0.1499 |      0.1495 |    0.023  |    0.0203 |               83.29 |             nan      |     73.04 |     106.97 |        73.43 |           69.69 |             0      |       5.385  |        0       |
| Clinical_ModernBERT_Control       | 8_ClinicalNLP            | fallback | True               |  0.5723 |   0.2568 |   0      |      0.1505 |      0.1499 |    0.0559 |    0.0639 |               83.27 |             nan      |     71.3  |      97.55 |        71.85 |           66.62 |             0.0068 |       1.6065 |        0       |
| PatchTST                          | 2_DeepForecasting        | fallback | True               |  0.551  |   0.2254 |   0      |      0.1502 |      0.1498 |    0.0264 |    0.0091 |               83.27 |             nan      |     73.01 |     106.74 |        73.45 |           69.3  |             0      |       5.2373 |        0       |
| AR(1)                             | 1_TimeSeries             | native   | True               |  0.508  |   0.1995 |   0      |      0.1511 |      0.1507 |    0.0244 |    0.011  |               83.23 |             nan      |     72.59 |     108.84 |        73.18 |           67.51 |             0      |       1.3874 |        0       |
| SARIMAX(1,0,1)(1,0,1,24)          | 1_TimeSeries             | native   | True               |  0.5178 |   0.2007 |   0      |      0.1513 |      0.1509 |    0.026  |    0.0218 |               83.22 |             nan      |     72.16 |     108.04 |        72.61 |           68.29 |             0      |      53.0365 |        0       |
| XGBoost_AFT                       | 6_SurvivalCompetingRisks | native   | True               |  0.7188 |   0.3545 |   0.2025 |      0.1467 |      0.1424 |    0.1124 |    0.0592 |               82.85 |             nan      |     64.49 |      91.66 |        65.77 |           53.56 |             0.0255 |      16.545  |        0       |
| Hybrid_Sys1_CQR_MDP               | 10_HybridStack           | native   | True               |  0.693  |   0.297  |   0.0882 |      0.1479 |      0.1465 |    0.0756 |    0.0537 |               82.8  |             nan      |     66.4  |      90.1  |        67.42 |           57.66 |             0.0136 |      21.9147 |        0       |
| Liquid_d1_2_Ultra                 | 9_System1DecisionModels  | mock     | False              |  0.6617 |   0.3614 |   0.3551 |      0.318  |      0.2533 |    0.4061 |    0.3257 |               58.99 |               0.1274 |    167.75 |     189.33 |       161.06 |          224.75 |            -0.1647 |     135      |        0.14502 |
| OpenJev_Qwen3_4B_Pointer          | 9_System1DecisionModels  | mock     | True               |  0.6625 |   0.359  |   0.3551 |      0.3202 |      0.2534 |    0.4084 |    0.3259 |               58.98 |               0.1274 |    168.35 |     189.99 |       161.62 |          225.62 |            -0.1647 |      28      |        0.01296 |
| Baseten_Mammoth_27B               | 9_System1DecisionModels  | mock     | True               |  0.6628 |   0.3665 |   0.3551 |      0.3218 |      0.2535 |    0.4096 |    0.3261 |               58.98 |               0.1306 |    168.72 |     190.54 |       161.95 |          226.39 |            -0.1647 |     112      |        0.04911 |
| Perplexity_Decider_v1_3           | 9_System1DecisionModels  | mock     | True               |  0.6625 |   0.3602 |   0.3551 |      0.3263 |      0.2537 |    0.4131 |    0.3267 |               58.97 |               0.1242 |    169.72 |     191.99 |       162.83 |          228.36 |            -0.1647 |     118      |        0.03887 |
| Liquid_d1_2B_Open                 | 9_System1DecisionModels  | mock     | True               |  0.6622 |   0.3652 |   0.3551 |      0.3239 |      0.2536 |    0.4114 |    0.3264 |               58.97 |               0.1274 |    169.22 |     191.22 |       162.4  |          227.28 |            -0.1647 |      18.6    |        0.00691 |
| Cloudflare_Clef_Flash_9B          | 9_System1DecisionModels  | mock     | True               |  0.6617 |   0.3632 |   0.3551 |      0.3241 |      0.2537 |    0.4119 |    0.3264 |               58.97 |               0.1242 |    169.35 |     191.25 |       162.53 |          227.41 |            -0.1647 |      68      |        0.12308 |
| Tiered_Cascade_Verdict_to_Decider | 9_System1Cascade         | mock     | True               |  0.6633 |   0.3619 |   0.3551 |      0.3343 |      0.2541 |    0.4191 |    0.3278 |               58.95 |               0.1242 |    171.51 |     194.54 |       164.48 |          231.36 |            -0.1647 |      85.4    |        0.02514 |
| Jev_1.14_SystemOne                | 9_System1DecisionModels  | mock     | False              |  0.6636 |   0.368  |   0.3551 |      0.336  |      0.2543 |    0.4209 |    0.3279 |               58.94 |               0.1369 |    171.99 |     195.01 |       164.9  |          232.34 |            -0.1647 |     145      |        0.13603 |
| Verdict_1.4_151M_CPU              | 9_System1DecisionModels  | mock     | True               |  0.6625 |   0.359  |   0.3551 |      0.3375 |      0.2543 |    0.4211 |    0.328  |               58.94 |               0.1369 |    172.15 |     195.53 |       165.01 |          233.03 |            -0.1647 |      14      |        0.00162 |
| OpenJev_DiffusionGemma_26B        | 9_System1DecisionModels  | mock     | True               |  0.6637 |   0.3691 |   0.3491 |      0.3235 |      0.2535 |    0.4101 |    0.3263 |               58.82 |               0.1178 |    168.97 |     191.17 |       162.12 |          227.25 |            -0.1647 |      94      |        0.02591 |

## 2. Uncertainty Intervals: MAPIE CQR vs. Liquid Native [p10, p90]

| method                             |   nominal_coverage |   empirical_coverage_all |   mean_width_min_all |   empirical_coverage_surge_d10 |   mean_width_min_surge_d10 |
|:-----------------------------------|-------------------:|-------------------------:|---------------------:|-------------------------------:|---------------------------:|
| MAPIE_CQR (mapie_v1_CQR)           |                0.9 |                   0.8631 |               265.41 |                         0.8788 |                     277.27 |
| Native_p10_p90 (Liquid_d1_2B_Open) |                0.8 |                   0.293  |               288.58 |                         0.2727 |                     377.64 |
| Native_p10_p90 (Liquid_d1_2_Ultra) |                0.8 |                   0.293  |               287.09 |                         0.2727 |                     375.25 |

## 3. AA-Symmetry Invariance & Cross-Question Batch Drift

| model_id                   | mechanism                      |   n_visits_audited |   aa_symmetry_score_0_100 |   noul_negation_flip_rate |   choice_reversal_flip_rate |   json_key_shuffle_flip_rate |   repeat_call_nondeterminism_rate |   mean_abs_dp_negation |   mean_abs_dp_choice_reversal |   mean_abs_dp_key_shuffle |   max_cross_question_batch_drift |   mean_cross_question_batch_drift |
|:---------------------------|:-------------------------------|-------------------:|--------------------------:|--------------------------:|----------------------------:|-----------------------------:|----------------------------------:|-----------------------:|------------------------------:|--------------------------:|---------------------------------:|----------------------------------:|
| jev-1.14.0                 | proprietary_system1            |                 80 |                     98.33 |                    0.025  |                      0      |                        0.025 |                                 0 |                0.01028 |                       0.00545 |                   0.007   |                          0.00224 |                           0.00103 |
| openjev-diffusiongemma-26b | discrete_diffusion_canvas      |                 80 |                     99.58 |                    0.0125 |                      0      |                        0     |                                 0 |                0.00464 |                       0.0024  |                   0.00366 |                          0.00357 |                           0.00156 |
| openjev-qwen3-4b           | pointer_head_order_invariant   |                 80 |                     99.58 |                    0      |                      0.0125 |                        0     |                                 0 |                0.00099 |                       0.0005  |                   0.00037 |                          0       |                           0       |
| liquid-d1.2-ultra          | lfm_omnimodal_decision         |                 80 |                    100    |                    0      |                      0      |                        0     |                                 0 |                0.00133 |                       0.00069 |                   0.00087 |                          0.00098 |                           0.0004  |
| liquid-d1-2b               | lfm3_vl_2b_edge                |                 80 |                    100    |                    0      |                      0      |                        0     |                                 0 |                0.00285 |                       0.00168 |                   0.0019  |                          0.00128 |                           0.00054 |
| perplexity-decider-v1.3    | marker_head_27b                |                 80 |                    100    |                    0      |                      0      |                        0     |                                 0 |                0.00073 |                       0.00034 |                   3e-05   |                          0.00053 |                           0.00022 |
| baseten-mammoth-27b        | qwen35_27b_abstention_symmetry |                 80 |                    100    |                    0      |                      0      |                        0     |                                 0 |                0.0007  |                       0.00037 |                   0.00034 |                          0.00075 |                           0.00035 |
| cloudflare-clef-flash      | joint_schema_head_brier_rl     |                 80 |                     99.17 |                    0      |                      0.025  |                        0     |                                 0 |                0.00605 |                       0.00347 |                   5e-05   |                          0.00566 |                           0.00237 |
| verdict-1.4-151m           | modernbert_151m_cpu            |                 80 |                     98.33 |                    0.0125 |                      0.0125 |                        0.025 |                                 0 |                0.00661 |                       0.00468 |                   0.00515 |                          0       |                           0       |

## 4. 2-Stage Tiered Edge-to-Frontier Cascade

```json
{
  "stage1_model": "verdict-1.4-151m",
  "stage2_model": "perplexity-decider-v1.3",
  "thresholds": [
    0.25,
    0.75
  ],
  "escalation_rate": 0.6051,
  "mean_expected_latency_ms": 85.4,
  "latency_savings_vs_stage2_pct": 27.63,
  "estimated_cost_usd_per_10k": 0.02514,
  "cost_savings_vs_stage2_pct": 4.79
}
```

## 5. Formal Statistical Hypothesis Tests (DeLong Non-Nested, LRT/Wald Nested, Modified DM)

```json
{
  "non_nested_delong_OpenJev4B_vs_LogGammaGLM": {
    "auc_a": 0.7459,
    "auc_b": 0.6625,
    "diff_b_minus_a": -0.0834,
    "z_stat": -1.9686,
    "p_value": 0.048999
  },
  "non_nested_delong_OpenJev4B_vs_Jev114": {
    "auc_a": 0.6636,
    "auc_b": 0.6625,
    "diff_b_minus_a": -0.0011,
    "z_stat": -1.0566,
    "p_value": 0.290704
  },
  "nested_LRT_Wald_OpenJev4B_added_to_HybridBase": {
    "ll_base": -130.564,
    "ll_full": -129.62,
    "lrt_chi2_df1": 1.8873,
    "lrt_p_value": 0.169511,
    "added_marker_coef": 3.0659,
    "wald_z": 1.3607,
    "wald_p_value": 0.173596
  },
  "modified_DM_MSE_all_AR1_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 3728.9951,
    "dm_hln_stat": 4.0813,
    "p_value": 5.7e-05
  },
  "modified_DM_MSE_all_LogGammaGLM_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": -509.8973,
    "dm_hln_stat": -1.298,
    "p_value": 0.195241
  }
}
```

## 6. TRIPOD+AI Subgroup Fairness & Clinical Safety

| model                    | axis                | subgroup       |   n |   prevalence_gt4h |    auroc |   ece_15bin |   aa_decision_score |   fnr_gt4h |   high_conf_error_rate |
|:-------------------------|:--------------------|:---------------|----:|------------------:|---------:|------------:|--------------------:|-----------:|-----------------------:|
| Log_Gamma_GLM            | ESI_Acuity          | ESI_2          |  76 |            0.4079 |   0.5842 |      0.1596 |               66.17 |     0.9032 |                 0.1053 |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_3          | 148 |            0.1554 |   0.5732 |      0.0599 |               85.18 |     1      |                 0.1149 |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_4          |  58 |            0      | nan      |      0.0558 |               99.75 |   nan      |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_5          |  15 |            0      | nan      |      0.027  |               99.95 |   nan      |                 0      |
| Log_Gamma_GLM            | ESI_Acuity          | ESI_MISSING    |  10 |            0.1    |   0.6667 |      0.1359 |               89.97 |     1      |                 0.1    |
| Log_Gamma_GLM            | Sex                 | F              | 155 |            0.1742 |   0.6849 |      0.0542 |               84.08 |     0.8889 |                 0.0839 |
| Log_Gamma_GLM            | Sex                 | M              | 159 |            0.195  |   0.8029 |      0.085  |               84.1  |     0.9032 |                 0.0818 |
| Log_Gamma_GLM            | Arrival_Transport   | AMBULANCE      | 104 |            0.25   |   0.7308 |      0.0933 |               79.94 |     0.7692 |                 0.0769 |
| Log_Gamma_GLM            | Arrival_Transport   | UNKNOWN        |  11 |            0.0909 |   0.8    |      0.174  |               91.63 |     1      |                 0      |
| Log_Gamma_GLM            | Arrival_Transport   | WALK IN        | 199 |            0.1558 |   0.7337 |      0.0467 |               85.84 |     1      |                 0.0905 |
| Log_Gamma_GLM            | Vitals_Completeness | CompleteVitals | 304 |            0.1875 |   0.7498 |      0.0559 |               83.9  |     0.8947 |                 0.0822 |
| Log_Gamma_GLM            | Vitals_Completeness | MissingVitals  |  10 |            0.1    |   0.6667 |      0.1359 |               89.97 |     1      |                 0.1    |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_2          |  76 |            0.4079 |   0.4806 |      0.1178 |               57.55 |     0.129  |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_3          | 148 |            0.1554 |   0.6143 |      0.3562 |               55.75 |     0.1739 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_4          |  58 |            0      | nan      |      0.4927 |               66.29 |   nan      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_5          |  15 |            0      | nan      |      0.4813 |               81.74 |   nan      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_MISSING    |  10 |            0.1    |   0      |      0.4171 |               41.45 |     1      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | F              | 155 |            0.1742 |   0.6367 |      0.338  |               58.84 |     0.1111 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | M              | 159 |            0.195  |   0.6807 |      0.3142 |               59.13 |     0.1935 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | AMBULANCE      | 104 |            0.25   |   0.6967 |      0.2656 |               59.93 |     0.0769 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | UNKNOWN        |  11 |            0.0909 |   0.7    |      0.3975 |               69.84 |     1      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | WALK IN        | 199 |            0.1558 |   0.6282 |      0.3536 |               57.89 |     0.1935 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | CompleteVitals | 304 |            0.1875 |   0.6776 |      0.323  |               59.56 |     0.1404 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | MissingVitals  |  10 |            0.1    |   0      |      0.4171 |               41.45 |     1      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_2          |  76 |            0.4079 |   0.4824 |      0.1173 |               57.56 |     0.129  |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_3          | 148 |            0.1554 |   0.6094 |      0.3559 |               55.76 |     0.1739 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_4          |  58 |            0      | nan      |      0.4926 |               66.3  |   nan      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_5          |  15 |            0      | nan      |      0.4813 |               81.74 |   nan      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_MISSING    |  10 |            0.1    |   0      |      0.4167 |               41.47 |     1      |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | F              | 155 |            0.1742 |   0.6357 |      0.3377 |               58.84 |     0.1111 |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | M              | 159 |            0.195  |   0.6794 |      0.314  |               59.14 |     0.1935 |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | AMBULANCE      | 104 |            0.25   |   0.6933 |      0.2652 |               59.93 |     0.0769 |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | UNKNOWN        |  11 |            0.0909 |   0.7    |      0.3974 |               69.84 |     1      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | WALK IN        | 199 |            0.1558 |   0.6271 |      0.3533 |               57.9  |     0.1935 |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | CompleteVitals | 304 |            0.1875 |   0.6768 |      0.3227 |               59.57 |     0.1404 |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | MissingVitals  |  10 |            0.1    |   0      |      0.4167 |               41.47 |     1      |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_2          |  76 |            0.4079 |   0.4409 |      0.2748 |               62.1  |     0.9032 |                 0.2105 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_3          | 148 |            0.1554 |   0.6654 |      0.0678 |               85.45 |     1      |                 0.0676 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_4          |  58 |            0      | nan      |      0.0692 |               99.55 |   nan      |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_5          |  15 |            0      | nan      |      0.0479 |               99.77 |   nan      |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_MISSING    |  10 |            0.1    |   0.1111 |      0.2323 |               88.42 |     1      |                 0.1    |
| Hybrid_Sys1_CQR_MDP      | Sex                 | F              | 155 |            0.1742 |   0.6858 |      0.0821 |               83.02 |     0.9259 |                 0.0839 |
| Hybrid_Sys1_CQR_MDP      | Sex                 | M              | 159 |            0.195  |   0.7092 |      0.1    |               82.58 |     0.9677 |                 0.0881 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | AMBULANCE      | 104 |            0.25   |   0.6568 |      0.104  |               76.73 |     0.9615 |                 0.0962 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | UNKNOWN        |  11 |            0.0909 |   0.8    |      0.1423 |               91.06 |     1      |                 0.0909 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | WALK IN        | 199 |            0.1558 |   0.688  |      0.0711 |               85.52 |     0.9355 |                 0.0804 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | CompleteVitals | 304 |            0.1875 |   0.7026 |      0.0542 |               82.62 |     0.9474 |                 0.0855 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | MissingVitals  |  10 |            0.1    |   0.1111 |      0.2323 |               88.42 |     1      |                 0.1    |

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