# FP16 Baseline Performance Report

## Environment
- OS: Windows 11 + WSL2 (Ubuntu 24.04)
- GPU: NVIDIA GeForce RTX 5090 (32GB)
- CUDA driver/toolkit: driver 591.74, CUDA 13.1 (host), PyTorch CUDA 13.0 (local)
- Triton: 25.12 (Triton Server 2.64.0)
- Model: mistralai/Mistral-7B-Instruct-v0.2

## Local Hugging Face (FP16)
From local sweep (prefill vs decode):
- Decode throughput: ~52 tok/s (stable across 128–2048 prompt tokens)
- Prefill cost grows with context length (expected attention scaling)
- Reserved VRAM grows with context due to KV cache

(See: `results/runs/local_hf_fp16_v2_*.json`)

## Triton HTTP (Python backend) — single request latency
From `results/runs/triton_http_*.json`:
- p50: 2144 ms
- p95: 2298 ms
- mean: 2170 ms

This measures end-to-end request latency (HTTP + Triton + Python backend generation).

## Triton HTTP — concurrency sweep (baseline)
From `results/runs/triton_concurrency_*.json`:

| Concurrency | Throughput (RPS) | p50 latency (ms) | p95 latency (ms) |
|---:|---:|---:|---:|
| 1 | 0.465 | 2113 | 2446 |
| 2 | 0.461 | 4315 | 4485 |
| 4 | 0.466 | 8557 | 8785 |
| 8 | 0.468 | 16930 | 17331 |

**Observation:** Throughput stays ~0.46–0.47 RPS as concurrency increases, while latency increases ~linearly.  
**Conclusion:** This Python backend baseline is effectively serialized; additional clients mainly increase queueing delay.

---

## Dynamic Batching + Batched Execute()

### Configuration Changes
- Converted Python backend `execute()` to true micro-batching (single tokenize + generate over request batch)
- Enabled Triton `dynamic_batching` with:
  - preferred_batch_size: [2, 4, 8]
  - max_queue_delay_microseconds: 2000

### Concurrency Scaling Results

| Concurrency | Throughput (RPS) | p50 Latency (ms) | p95 Latency (ms) |
|------------|------------------|------------------|------------------|
| 1 | 0.448 | 2217 | 2293 |
| 2 | 0.779 | 2628 | 2679 |
| 4 | 0.782 | 5046 | 5290 |
| 8 | 1.494 | 5360 | 5503 |

### Observations

1. Without dynamic batching, throughput remained flat (~0.45 RPS) as concurrency increased.
2. After enabling batching, throughput scales up to ~1.49 RPS at concurrency=8 (~3.3× improvement).
3. Latency increases sub-linearly relative to throughput gains, indicating effective GPU utilization via batch formation.
4. The GPU is now amortizing prefill + decode cost across multiple requests.

### Systems Insight

The limiting factor is decode-bound generation throughput. Batching improves arithmetic intensity but does not eliminate autoregressive token dependency. Further gains would require:
- TensorRT-LLM backend
- KV cache optimization
- Speculative decoding
- Multi-instance scaling

