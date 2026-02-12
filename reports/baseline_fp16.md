# FP16 Baseline Performance Report

## Setup
- Host OS: Windows 11 + WSL2 (Ubuntu 24.04)
- GPU: NVIDIA GeForce RTX 5090 (32 GB)
- PyTorch (local): 2.10.0+cu130
- Triton: 25.12 (Triton Server 2.64.0)
- Model: mistralai/Mistral-7B-Instruct-v0.2

## Local HuggingFace (FP16) — Prefill vs Decode
From `results/runs/local_hf_fp16_v2_*.json`:

| Prompt (target) | Input tokens p50 | Prefill p50 (ms) | Decode tok/s p50 | E2E p50 (ms) | Reserved VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|
| 128  | 143  | 25.32  | 52.261 | 2474.48 | 13900 |
| 512  | 527  | 58.00  | 52.332 | 2503.78 | 14088 |
| 1024 | 1039 | 130.35 | 52.368 | 2575.76 | 14454 |
| 2048 | 2063 | 333.57 | 52.121 | 2789.43 | 15624 |

Observations:
- Decode throughput is stable (~52 tok/s) across contexts up to ~2k tokens.
- Prefill cost increases with context as expected (attention cost).
- Reserved VRAM grows with context due to KV cache.

## Triton HTTP (Python backend) — End-to-end latency
From `results/runs/triton_http_*.json`:

- p50: 2144.39 ms
- p95: 2297.54 ms
- mean: 2170.44 ms

Notes:
- This benchmark measures request-level latency (HTTP + Triton + Python backend + full generation).
- Decode tok/s is not directly reported because the backend returns the full text response.

## Next optimization steps
1. Add concurrency sweep + dynamic batching experiments (Triton strength).
2. Move from Python backend to an optimized backend (e.g., TensorRT-LLM) for higher tok/s.
3. Add metrics capture (GPU util, VRAM, server-side queue time).
