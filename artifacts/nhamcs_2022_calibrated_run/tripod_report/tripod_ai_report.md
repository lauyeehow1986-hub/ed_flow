# Unified TRIPOD+AI & System-1 Decision Index ED Patient Flow Report (v3.2)

- **Test Cohort:** 1658 ED visits (`>4h` prevalence: 43.79%) | **Total Models Evaluated:** 32

## 1. Unified Track A Leaderboard (Traditional Clinical/Biostat + ML/Survival + 13 System-1 & Hybrid)

| model                             | paradigm                 | mode     | on_prem_phi_safe   |   auroc |   pr_auc |   f1_0.5 |   brier_raw |   brier_cal |   ece_raw |   ece_cal |   aa_decision_score |   all_pass_visit_acc |   mae_all |   rmse_all |   mae_normal |   mae_surge_d10 |   net_benefit_0.30 |   latency_ms |   cost_usd_10k |
|:----------------------------------|:-------------------------|:---------|:-------------------|--------:|---------:|---------:|------------:|------------:|----------:|----------:|--------------------:|---------------------:|----------:|-----------:|-------------:|----------------:|-------------------:|-------------:|---------------:|
| CatBoost_NativeText               | 7_TabularML              | native   | True               |  0.6882 |   0.6074 |   0.4971 |      0.2217 |      0.2211 |    0.0478 |    0.0423 |               70.4  |               0.3323 |    193.87 |     387.03 |       192.44 |          206.91 |             0.2271 |      84.637  |        0       |
| Hybrid_NoSys1_Base                | 10_HybridStack           | native   | True               |  0.6798 |   0.6033 |   0.3285 |      0.228  |      0.2278 |    0.0642 |    0.067  |               69.01 |             nan      |    196.04 |     388.74 |       193.76 |          216.75 |             0.225  |       0      |        0       |
| LightGBM_Gamma                    | 7_TabularML              | native   | True               |  0.6501 |   0.5729 |   0.3981 |      0.2352 |      0.2308 |    0.0712 |    0.0348 |               68.86 |               0.3197 |    193.73 |     394.59 |       191.11 |          217.61 |             0.2069 |       7.3979 |        0       |
| Hybrid_Sys1_CQR_MDP               | 10_HybridStack           | native   | True               |  0.6785 |   0.6015 |   0.3237 |      0.2282 |      0.228  |    0.0624 |    0.0662 |               68.82 |             nan      |    195.81 |     388.33 |       193.52 |          216.75 |             0.2214 |       5.5849 |        0       |
| Clinical_ModernBERT_Control       | 8_ClinicalNLP            | fallback | True               |  0.6439 |   0.5723 |   0.4126 |      0.2332 |      0.2312 |    0.0552 |    0.0327 |               68.69 |             nan      |    196.47 |     386.95 |       194.95 |          210.35 |             0.2111 |       1.7303 |        0       |
| XGBoost_AFT                       | 6_SurvivalCompetingRisks | native   | True               |  0.6319 |   0.5575 |   0.4107 |      0.2353 |      0.2335 |    0.0474 |    0.0214 |               68.42 |             nan      |    186.55 |     404.99 |       184.86 |          201.96 |             0.207  |       3.1732 |        0       |
| Spline_Gamma_GAM                  | 0_ClassicalBiostat       | native   | True               |  0.6208 |   0.5489 |   0.357  |      0.2415 |      0.2363 |    0.0728 |    0.0306 |               67.98 |             nan      |    199.45 |     389.7  |       196.61 |          225.37 |             0.197  |       0.25   |        0       |
| CoxianPhaseType_2Phase            | 3_MarkovPhaseType        | native   | True               |  0.6072 |   0.5056 |   0.2672 |      0.234  |      0.234  |    0.0174 |    0.0175 |               67.79 |             nan      |    196.07 |     392.25 |       193.29 |          221.45 |             0.2143 |       0.1362 |        0       |
| CTMC_Expm                         | 3_MarkovPhaseType        | native   | True               |  0.6069 |   0.5039 |   0.2672 |      0.2346 |      0.2341 |    0.0119 |    0.0113 |               67.79 |             nan      |    197.5  |     392.25 |       194.68 |          223.19 |             0.2143 |       0.1362 |        0       |
| DTMC_15min                        | 3_MarkovPhaseType        | native   | True               |  0.6069 |   0.5039 |   0.2672 |      0.2344 |      0.2342 |    0.0161 |    0.015  |               67.78 |             nan      |    197.5  |     392.25 |       194.68 |          223.19 |             0.2143 |       0.1362 |        0       |
| ESI_5Level_TriageOnly             | 0_ClinicalScore          | native   | True               |  0.6072 |   0.5056 |   0.2672 |      0.2387 |      0.2359 |    0.0663 |    0.0444 |               67.7  |             nan      |    197.8  |     391.8  |       195.04 |          222.94 |             0.2143 |       0.05   |        0       |
| Hawkes_CrowdingSDE                | 5_PointProcessSDE        | native   | True               |  0.6145 |   0.5326 |   0.2672 |      0.2387 |      0.2361 |    0.0678 |    0.0493 |               67.69 |             nan      |    197.85 |     392.33 |       194.84 |          225.3  |             0.2143 |       0.4688 |        0       |
| CoxPH_Survival                    | 6_SurvivalCompetingRisks | native   | True               |  0.6338 |   0.5555 |   0.2775 |      0.2367 |      0.2352 |    0.0613 |    0.054  |               67.67 |             nan      |    197.17 |     388.24 |       194.62 |          220.37 |             0.2127 |       1.2715 |        0       |
| Log_Gamma_GLM                     | 0_ClassicalBiostat       | native   | True               |  0.6255 |   0.5498 |   0.3307 |      0.2399 |      0.2351 |    0.0822 |    0.0474 |               67.62 |             nan      |    195.72 |     388.37 |       193.48 |          216.12 |             0.2113 |       0.25   |        0       |
| FineGray_CompetingRisks           | 0_ClassicalBiostat       | native   | True               |  0.5846 |   0.5122 |   0.213  |      0.2457 |      0.2415 |    0.0681 |    0.0303 |               66.75 |             nan      |    195.72 |     388.37 |       193.48 |          216.12 |             0.1977 |       0.25   |        0       |
| SimPy_DES_PM4Py                   | 4_QueueingDES            | native   | True               |  0.6105 |   0.509  |   0      |      0.2886 |      0.2411 |    0.2298 |    0.0703 |               66.05 |             nan      |    190.24 |     415.93 |       188.44 |          206.6  |             0.201  |       6.4215 |        0       |
| DeepHit_CompetingRisks            | 6_SurvivalCompetingRisks | native   | True               |  0.6612 |   0.5868 |   0      |      0.2426 |      0.2417 |    0.0798 |    0.0994 |               66.02 |             nan      |    196.05 |     398.18 |       193.38 |          220.34 |             0.197  |      36.3286 |        0       |
| NEWS2_RCP2017_Bedside             | 0_ClinicalScore          | native   | True               |  0.5428 |   0.4658 |   0      |      0.2504 |      0.2462 |    0.068  |    0.0178 |               65.8  |             nan      |    204.16 |     402.61 |       201.51 |          228.26 |             0.197  |       0.05   |        0       |
| SARIMAX(1,0,1)(1,0,1,24)          | 1_TimeSeries             | native   | True               |  0.516  |   0.4564 |   0      |      0.2506 |      0.2464 |    0.0677 |    0.0177 |               65.79 |             nan      |    193.93 |     420.31 |       191.94 |          212.03 |             0.197  |      10.1531 |        0       |
| AR(1)                             | 1_TimeSeries             | native   | True               |  0.5041 |   0.4316 |   0      |      0.2507 |      0.2464 |    0.0678 |    0.0173 |               65.79 |             nan      |    198.71 |     424.71 |       197.14 |          212.95 |             0.197  |       0.3236 |        0       |
| TemporalFusionTransformer         | 2_DeepForecasting        | fallback | True               |  0.4902 |   0.4285 |   0      |      0.251  |      0.2465 |    0.0676 |    0.0183 |               65.78 |             nan      |    194.16 |     421.58 |       192.26 |          211.49 |             0.197  |       0.8277 |        0       |
| PatchTST                          | 2_DeepForecasting        | fallback | True               |  0.4902 |   0.4314 |   0      |      0.2508 |      0.2465 |    0.0677 |    0.0173 |               65.78 |             nan      |    193.77 |     419.45 |       191.64 |          213.18 |             0.197  |       0.7764 |        0       |
| Liquid_d1_2_Ultra                 | 9_System1DecisionModels  | mock     | False              |  0.6165 |   0.5206 |   0.633  |      0.2536 |      0.2465 |    0.1286 |    0.0827 |               65.12 |               0.2467 |    203.13 |     398.32 |       197.41 |          255.18 |             0.197  |     135      |        0.14653 |
| OpenJev_DiffusionGemma_26B        | 9_System1DecisionModels  | mock     | True               |  0.6142 |   0.5196 |   0.6323 |      0.2549 |      0.2465 |    0.1325 |    0.0827 |               65.09 |               0.2491 |    203.4  |     398.11 |       197.6  |          256.25 |             0.197  |      94      |        0.02621 |
| Baseten_Mammoth_27B               | 9_System1DecisionModels  | mock     | True               |  0.6156 |   0.5203 |   0.633  |      0.2546 |      0.2466 |    0.1325 |    0.0826 |               65.08 |               0.2479 |    203.42 |     398.19 |       197.66 |          255.95 |             0.197  |     112      |        0.04961 |
| Verdict_1.4_151M_CPU              | 9_System1DecisionModels  | mock     | True               |  0.6154 |   0.519  |   0.633  |      0.2588 |      0.2467 |    0.1432 |    0.0826 |               65.08 |               0.24   |    204.35 |     397.67 |       198.33 |          259.18 |             0.197  |      14      |        0.00164 |
| Liquid_d1_2B_Open                 | 9_System1DecisionModels  | mock     | True               |  0.6152 |   0.5207 |   0.633  |      0.2552 |      0.2467 |    0.1342 |    0.0826 |               65.08 |               0.2485 |    203.56 |     398.11 |       197.76 |          256.36 |             0.197  |      18.6    |        0.00698 |
| Perplexity_Decider_v1_3           | 9_System1DecisionModels  | mock     | True               |  0.6155 |   0.5204 |   0.633  |      0.2558 |      0.2466 |    0.1357 |    0.0826 |               65.08 |               0.2467 |    203.67 |     398.03 |       197.84 |          256.79 |             0.197  |     118      |        0.03931 |
| OpenJev_Qwen3_4B_Pointer          | 9_System1DecisionModels  | mock     | True               |  0.6154 |   0.519  |   0.633  |      0.2542 |      0.2466 |    0.1316 |    0.0826 |               65.08 |               0.2491 |    203.34 |     398.26 |       197.6  |          255.63 |             0.197  |      28      |        0.0131  |
| Jev_1.14_SystemOne                | 9_System1DecisionModels  | mock     | False              |  0.6145 |   0.5202 |   0.633  |      0.2586 |      0.2468 |    0.143  |    0.0825 |               65.07 |               0.24   |    204.39 |     397.75 |       198.41 |          258.89 |             0.197  |     145      |        0.13758 |
| Cloudflare_Clef_Flash_9B          | 9_System1DecisionModels  | mock     | True               |  0.6155 |   0.5204 |   0.633  |      0.2554 |      0.2468 |    0.1352 |    0.083  |               65.07 |               0.2479 |    203.64 |     398.09 |       197.85 |          256.4  |             0.197  |      68      |        0.12448 |
| Tiered_Cascade_Verdict_to_Decider | 9_System1Cascade         | mock     | True               |  0.6156 |   0.5207 |   0.633  |      0.2573 |      0.2468 |    0.1389 |    0.0819 |               65.07 |               0.2467 |    203.99 |     397.92 |       198.08 |          257.85 |             0.197  |     113.42   |        0.03476 |

## 2. Uncertainty Intervals: MAPIE CQR vs. Liquid Native [p10, p90]

| method                             |   nominal_coverage |   empirical_coverage_all |   mean_width_min_all |   empirical_coverage_surge_d10 |   mean_width_min_surge_d10 |
|:-----------------------------------|-------------------:|-------------------------:|---------------------:|-------------------------------:|---------------------------:|
| MAPIE_CQR (mapie_v1_CQR)           |                0.9 |                   0.9138 |              1024.46 |                         0.9207 |                     982.32 |
| Native_p10_p90 (Liquid_d1_2B_Open) |                0.8 |                   0.4735 |               289.89 |                         0.3415 |                     348.21 |
| Native_p10_p90 (Liquid_d1_2_Ultra) |                0.8 |                   0.4753 |               288.37 |                         0.3415 |                     345.91 |

## 3. AA-Symmetry Invariance & Cross-Question Batch Drift

| model_id                   | mechanism                      |   n_visits_audited |   aa_symmetry_score_0_100 |   noul_negation_flip_rate |   choice_reversal_flip_rate |   json_key_shuffle_flip_rate |   repeat_call_nondeterminism_rate |   mean_abs_dp_negation |   mean_abs_dp_choice_reversal |   mean_abs_dp_key_shuffle |   max_cross_question_batch_drift |   mean_cross_question_batch_drift |
|:---------------------------|:-------------------------------|-------------------:|--------------------------:|--------------------------:|----------------------------:|-----------------------------:|----------------------------------:|-----------------------:|------------------------------:|--------------------------:|---------------------------------:|----------------------------------:|
| jev-1.14.0                 | proprietary_system1            |                 80 |                     98.33 |                         0 |                      0.05   |                            0 |                                 0 |                0.01064 |                       0.00595 |                   0.00812 |                          0.00231 |                           0.00111 |
| openjev-diffusiongemma-26b | discrete_diffusion_canvas      |                 80 |                    100    |                         0 |                      0      |                            0 |                                 0 |                0.00567 |                       0.00294 |                   0.00418 |                          0.00362 |                           0.00168 |
| openjev-qwen3-4b           | pointer_head_order_invariant   |                 80 |                     99.58 |                         0 |                      0.0125 |                            0 |                                 0 |                0.00091 |                       0.00053 |                   0.00042 |                          0       |                           0       |
| liquid-d1.2-ultra          | lfm_omnimodal_decision         |                 80 |                     99.58 |                         0 |                      0.0125 |                            0 |                                 0 |                0.00176 |                       0.00071 |                   0.00098 |                          0.00099 |                           0.00048 |
| liquid-d1-2b               | lfm3_vl_2b_edge                |                 80 |                    100    |                         0 |                      0      |                            0 |                                 0 |                0.00331 |                       0.00189 |                   0.00216 |                          0.00131 |                           0.00063 |
| perplexity-decider-v1.3    | marker_head_27b                |                 80 |                    100    |                         0 |                      0      |                            0 |                                 0 |                0.00077 |                       0.00041 |                   3e-05   |                          0.00052 |                           0.00023 |
| baseten-mammoth-27b        | qwen35_27b_abstention_symmetry |                 80 |                    100    |                         0 |                      0      |                            0 |                                 0 |                0.0008  |                       0.00036 |                   0.00039 |                          0.00074 |                           0.00039 |
| cloudflare-clef-flash      | joint_schema_head_brier_rl     |                 80 |                     99.58 |                         0 |                      0.0125 |                            0 |                                 0 |                0.0064  |                       0.00394 |                   6e-05   |                          0.00555 |                           0.00291 |
| verdict-1.4-151m           | modernbert_151m_cpu            |                 80 |                    100    |                         0 |                      0      |                            0 |                                 0 |                0.00867 |                       0.00483 |                   0.00603 |                          0       |                           0       |

## 4. 2-Stage Tiered Edge-to-Frontier Cascade

```json
{
  "stage1_model": "verdict-1.4-151m",
  "stage2_model": "perplexity-decider-v1.3",
  "thresholds": [
    0.25,
    0.75
  ],
  "escalation_rate": 0.8426,
  "mean_expected_latency_ms": 113.42,
  "latency_savings_vs_stage2_pct": 3.88,
  "estimated_cost_usd_per_10k": 0.03476,
  "cost_savings_vs_stage2_pct": -31.65
}
```

## 5. Formal Statistical Hypothesis Tests (DeLong Non-Nested, LRT/Wald Nested, Modified DM)

```json
{
  "non_nested_delong_OpenJev4B_vs_LogGammaGLM": {
    "auc_a": 0.6255,
    "auc_b": 0.6154,
    "diff_b_minus_a": -0.0101,
    "z_stat": -0.8032,
    "p_value": 0.421831
  },
  "non_nested_delong_OpenJev4B_vs_Jev114": {
    "auc_a": 0.6145,
    "auc_b": 0.6154,
    "diff_b_minus_a": 0.0009,
    "z_stat": 0.888,
    "p_value": 0.374566
  },
  "nested_LRT_Wald_OpenJev4B_added_to_HybridBase": {
    "ll_base": -1054.803,
    "ll_full": -1054.664,
    "lrt_chi2_df1": 0.2783,
    "lrt_p_value": 0.597811,
    "added_marker_coef": 0.213,
    "wald_z": 0.5273,
    "wald_p_value": 0.597957
  },
  "modified_DM_MSE_all_AR1_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 29578.2248,
    "dm_hln_stat": 8.5362,
    "p_value": 0.0
  },
  "modified_DM_MSE_all_LogGammaGLM_vs_Hybrid": {
    "loss": "mse",
    "mean_loss_diff_a_minus_b": 31.375,
    "dm_hln_stat": 0.0143,
    "p_value": 0.988574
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
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.5437 |      0.0591 |               65.27 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.464  |      0.1068 |               68.63 |     0.0088 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.5218 |      0.0116 |               64.64 |     0.0193 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.4937 |      0.2244 |               72.18 |     0.8571 |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.355  |      0.2867 |               82.86 |     1      |                 0      |
| OpenJev_Qwen3_4B_Pointer | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.5456 |      0.1976 |               55.92 |     0.0093 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | F              |  879 |            0.4414 |  0.6067 |      0.0798 |               65.3  |     0.1057 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Sex                 | M              |  779 |            0.4339 |  0.6253 |      0.088  |               64.83 |     0.1154 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.553  |      0.0618 |               68.54 |     0.039  |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.7384 |      0.2044 |               68.07 |     0      |                 0      |
| OpenJev_Qwen3_4B_Pointer | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.5977 |      0.1076 |               64.29 |     0.1353 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.6273 |      0.0597 |               68.03 |     0.1224 |                 0      |
| OpenJev_Qwen3_4B_Pointer | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.5662 |      0.2043 |               58.02 |     0.0649 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.55   |      0.0693 |               65.26 |     0      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.4649 |      0.0932 |               68.63 |     0.0088 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.525  |      0.0124 |               64.64 |     0.0193 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.4976 |      0.2231 |               72.36 |     0.8701 |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.33   |      0.284  |               82.93 |     1      |                 0      |
| Liquid_d1_2_Ultra        | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.5475 |      0.1977 |               55.92 |     0.0093 |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | F              |  879 |            0.4414 |  0.6081 |      0.0799 |               65.42 |     0.1057 |                 0      |
| Liquid_d1_2_Ultra        | Sex                 | M              |  779 |            0.4339 |  0.6268 |      0.0867 |               64.77 |     0.1183 |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.5539 |      0.0634 |               68.55 |     0.039  |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.7488 |      0.2038 |               68.08 |     0      |                 0      |
| Liquid_d1_2_Ultra        | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.5994 |      0.1075 |               64.33 |     0.1371 |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.6294 |      0.0595 |               68.08 |     0.1241 |                 0      |
| Liquid_d1_2_Ultra        | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.5652 |      0.2044 |               58.03 |     0.0649 |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_1          |   18 |            0.5556 |  0.6    |      0.0587 |               68.64 |     0.2    |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_2          |  184 |            0.6196 |  0.6258 |      0.0724 |               69.58 |     0.1579 |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_3          |  790 |            0.5241 |  0.6056 |      0.1053 |               62.33 |     0.8841 |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_4          |  308 |            0.25   |  0.53   |      0.0279 |               78.14 |     1      |                 0.0227 |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_5          |   29 |            0.1379 |  0.58   |      0.0804 |               86.87 |     1      |                 0      |
| Hybrid_Sys1_CQR_MDP      | ESI_Acuity          | ESI_MISSING    |  329 |            0.3252 |  0.643  |      0.051  |               73.65 |     0.9533 |                 0      |
| Hybrid_Sys1_CQR_MDP      | Sex                 | F              |  879 |            0.4414 |  0.6854 |      0.0753 |               68.86 |     0.7861 |                 0.0046 |
| Hybrid_Sys1_CQR_MDP      | Sex                 | M              |  779 |            0.4339 |  0.6711 |      0.056  |               68.76 |     0.7811 |                 0.0039 |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | AMBULANCE      |  264 |            0.5833 |  0.6029 |      0.0949 |               65.82 |     0.474  |                 0      |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | UNKNOWN        |   50 |            0.5    |  0.7136 |      0.1163 |               68.3  |     0.8    |                 0      |
| Hybrid_Sys1_CQR_MDP      | Arrival_Transport   | WALK IN        | 1344 |            0.407  |  0.6744 |      0.0608 |               69.42 |     0.8702 |                 0.0052 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | CompleteVitals | 1169 |            0.4893 |  0.6707 |      0.0902 |               66.5  |     0.7552 |                 0.0043 |
| Hybrid_Sys1_CQR_MDP      | Vitals_Completeness | MissingVitals  |  489 |            0.3149 |  0.6511 |      0.061  |               74.35 |     0.8896 |                 0.0041 |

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