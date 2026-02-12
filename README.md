
# LLM Systems Lab

A systems-focused lab for serving and benchmarking Large Language Models using CUDA, PyTorch (FP16), HuggingFace Transformers, and Triton Inference Server.

Target model:
mistralai/Mistral-7B-Instruct-v0.2 (FP16)

GPU:
NVIDIA GeForce RTX 5090 (32GB)

------------------------------------------------------------

ARCHITECTURE

Windows 11 Host
    |
    |  (WSL2 Ubuntu 24.04)
    v
Benchmark Scripts  --->  Triton Inference Server (Docker)
                               |
                               v
                      Python Backend (model.py)
                               |
                               v
                      HuggingFace Cache (Docker Volume)
                               |
                               v
                          RTX 5090 GPU

System Flow:
1. Benchmark scripts send HTTP requests to Triton.
2. Triton routes requests to the Python backend.
3. Backend loads model weights from HuggingFace cache.
4. Model runs on RTX 5090 using FP16.

------------------------------------------------------------

ENVIRONMENT

OS: Windows 11 + WSL2 Ubuntu 24.04  
GPU: NVIDIA RTX 5090 (32GB)  
CUDA Driver: 591.74  
PyTorch: 2.10.0 (CUDA 13.x)  
Triton: 25.12 (Server 2.64.0)  
Precision: FP16  

------------------------------------------------------------

PROJECT STRUCTURE

llm-systems-lab/

- docker/
    - Dockerfile.triton-py
    - docker-compose.triton.yml

- triton/
    - model_repo/
        - mistral7b_python/
            - config.pbtxt
            - 1/
                - model.py

- scripts/
    - benchmark_local_hf.py
    - benchmark_triton_http.py
    - benchmark_triton_concurrency.py

- results/
    - runs/

- reports/
    - baseline_fp16.md

- README.md

------------------------------------------------------------

RUNNING TRITON

From WSL:

docker compose -f docker/docker-compose.triton.yml up

Health check:

curl http://127.0.0.1:8000/v2/health/live
curl http://127.0.0.1:8000/v2/health/ready

Expected response: HTTP 200 OK

------------------------------------------------------------

LOCAL FP16 BASELINE (HUGGINGFACE)

Measured results:

- Decode throughput ≈ 52 tokens/sec
- Prefill cost increases with context length
- VRAM grows with KV cache size

Observations:

- Decode throughput stable across 128–2048 token prompts.
- Prefill latency scales with prompt length.
- GPU memory increases due to KV cache.

Artifacts:
results/runs/local_hf_fp16_v2_*.json

------------------------------------------------------------

TRITON HTTP BASELINE (SINGLE REQUEST)

From results/runs/triton_http_*.json

Latency:

p50  ≈ 2144 ms  
p95  ≈ 2298 ms  
mean ≈ 2170 ms  

This includes:
HTTP + Triton + Python backend + full generation.

------------------------------------------------------------

TRITON CONCURRENCY SWEEP (PYTHON BACKEND)

From results/runs/triton_concurrency_*.json

Concurrency 1:
Throughput ≈ 0.465 RPS
p50 latency ≈ 2113 ms

Concurrency 2:
Throughput ≈ 0.461 RPS
p50 latency ≈ 4315 ms

Concurrency 4:
Throughput ≈ 0.466 RPS
p50 latency ≈ 8557 ms

Concurrency 8:
Throughput ≈ 0.468 RPS
p50 latency ≈ 16930 ms

Observations:

- Throughput remains ~0.46–0.47 RPS.
- Latency scales linearly with concurrency.
- Execution is effectively serialized in Python backend.
- Increased concurrency increases queueing delay, not throughput.

Conclusion:
This baseline does not leverage true batching.

------------------------------------------------------------

KEY SYSTEMS INSIGHTS

Prefill vs Decode:
- Prefill cost grows with prompt length.
- Decode throughput remains stable.
- VRAM usage tied to KV cache size.

Triton Python Backend:
- Default implementation serializes generation.
- Concurrency does not improve throughput.
- Proper batching is required to unlock Triton performance.

------------------------------------------------------------

NEXT OPTIMIZATION STEPS

- Implement true micro-batching inside Python backend.
- Enable Triton dynamic batching:
    - max_batch_size
    - preferred_batch_size
    - max_queue_delay_microseconds
- Measure throughput scaling.
- Compare Python backend vs optimized backend (TensorRT-LLM).
- Add GPU utilization and queue metrics.

------------------------------------------------------------

PURPOSE

This lab demonstrates:

- Real serving behavior of LLMs
- Latency vs throughput tradeoffs
- GPU memory scaling
- Concurrency effects
- Systems-level benchmarking


------------------------------------------------------------

SUMMARY

✓ Local FP16 baseline  
✓ Triton serving baseline  
✓ Concurrency sweep  
✓ Artifact-driven benchmarking  
✓ Systems analysis  

This repository focuses on understanding how LLMs behave in production serving environments, not just running inference.
