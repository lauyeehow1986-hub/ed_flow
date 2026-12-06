# Leakage, Schema, System-1 Decision Matrix & Statistical Rigor Rules (v3)

## 1. MIMIC-IV-ED and MC-MED Schema Invariants

- **Date Shifting:** MIMIC-IV-ED shifts every `subject_id` to a random year between 2100 and 2200 while preserving time of day, day of week, and seasonality. MC-MED similarly shifts every MRN to 2150-2350. Never compute inter-patient queue crowding from raw shifted timestamps.
- **Missing Triage Timestamp:** MIMIC-IV-ED `triage` has no timestamp column. Per MIMICEL convention, use `edstays.intime + INTERVAL 1 SECOND`.
- **Pyxis Deduplication:** Deduplicate `pyxis` on `(stay_id, med_rn)` because multiple `gsn_rn` rows represent a single medication dispensation.
- **Post-Discharge Leakage:** Never include `diagnosis` columns in arrival or triage features. Enforce MEDS `predictionTime` cutoffs.
- **Competing-Risk Dispositions:** Map all 8 `edstays.disposition` labels to 4 competing risks: `HOME`, `ADMITTED`, `RENEGED`, and `TRANSFER_EXPIRED`.

## 2. Paradigm 9 Multi-Architecture System-1 Decision Model Matrix

| Model ID | Backbone / Mechanism | License & PHI Safety | Wire Protocol | Key Differentiator |
| :--- | :--- | :--- | :--- | :--- |
| `jev-1.14.0` | Proprietary System-1 | Proprietary Hosted (BAA req.) | `/v1/systemone` | Original baseline (`Noul`, `Choice`, `Score`, `Box`) |
| `openjev-diffusiongemma-26b` | DiffusionGemma 26B-A4B discrete diffusion | Apache-2.0 (On-Prem PHI Safe) | `/v1/systemone` or `/v1/decisions` | Entropy-triggered 4-sample re-read |
| `openjev-qwen3-4b` | Qwen3 4B pointer head (LM head stripped) | Apache-2.0 (On-Prem PHI Safe) | `/v1/systemone` | Question-order invariant; 0.01-0.04 ECE |
| `liquid-d1.2` / `d1.2-ultra` / `d1.3-ultra` | LFM omnimodal decision | Proprietary Hosted (BAA req.) | Liquid `/v1/systemone` | Native `number` `[p10, p90]` interval & `found: false` |
| `liquid-d1-2b` / `d1-omni-600m` | LFM3-VL-2B / LFM2.5-Encoder-350M | LFM Open License v1.0 (<$10M rev) | Liquid / Local ONNX/MLX | Edge latency (5.7-18.6 ms) + native `[p10, p90]` |
| `perplexity-decider-v1.3` | 27B `<|marker|>` decision head | Apache-2.0 (On-Prem PHI Safe) | `/v1/decisions` | 0.27% transformation flip, 0.00% repeat drift |
| `baseten-mammoth-27b` | Qwen3.5-27B abstention fine-tuned | MIT (On-Prem PHI Safe) | `/v1/decisions` | 99% AA-Symmetry consistency + clinical abstention |
| `cloudflare-clef-flash` | Frozen Qwen3.5-9B + joint schema head | Apache-2.0 (On-Prem PHI Safe) | `/v1/systemone` (vLLM pooling) | Brier-loss RL; cross-question joint scoring |
| `vllm-d3-turbo` | Qwen3.5 26.09B `prefix_bidir` read-once | Apache-2.0 (On-Prem PHI Safe) | Local HF `AutoModel.system_one` | 131K longitudinal context; read-once scaling |
| `verdict-1.4-151m` | ModernBERT 151M encoder | Apache-2.0 (On-Prem PHI Safe) | Local CPU / OpenJev | Zero-GPU CPU Stage-1 cascade screener |
