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

## Instance Scaling Experiment (Single GPU)

### Experiment

Changed:

instance_group [{ kind: KIND_GPU count: 1 }]

to:

instance_group [{ kind: KIND_GPU count: 2 }]

while keeping dynamic batching enabled.

### Results (Concurrency = 8)

| Configuration | Throughput (RPS) | p50 (ms) | p95 (ms) |
|--------------|------------------|----------|----------|
| 1 instance  | 1.49 | ~5360 | ~5503 |
| 2 instances | 0.93 | ~8460 | ~10959 |

### Observation

Adding a second model instance on the same GPU **reduced throughput by ~37%** and increased latency.

### Root Cause

- Two full model replicas compete for GPU memory
- KV cache fragmentation increases
- CUDA context switching overhead increases
- Dynamic batching efficiency decreases (smaller effective batches per instance)

### Conclusion

For large decoder-only LLMs on a single high-memory GPU:
- Dynamic batching > multi-instance replication
- Instance scaling is beneficial only when:
  - The model is small relative to GPU capacity
  - Workload is CPU-bound
  - Requests are extremely short

This experiment demonstrates that naive horizontal scaling within a single GPU can degrade performance.