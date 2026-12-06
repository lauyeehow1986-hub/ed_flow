# Antigravity Neon Orchestrator MCP Config, vLLM Serving & Manifest (v3)

```bash
vllm serve Cloudflare/clef-flash --port 8004 --max-model-len 16384
docker compose -f openjev/docker-compose.yml up -d
vllm serve baselabs/mammoth-1 --port 8007
```

```bash
uv sync
uv run pytest tests/test_leakage_and_models.py -v
uv run mcp dev scripts/ed_flow_bench_mcp.py
uv run python scripts/03_models_benchmark.py --output-dir artifacts/benchmark_run --decision-mode mock --seed 42
uv run python scripts/04_evaluate_tripod_ai.py --input-dir artifacts/benchmark_run --report-dir artifacts/tripod_report
```
