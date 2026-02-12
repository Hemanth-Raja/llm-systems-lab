import os, time, json, statistics
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

RUNS_DIR = Path("results/runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
DTYPE = torch.float16

PROMPTS = [
    "Explain Triton dynamic batching in 5 bullet points.",
    "Summarize FSDP vs DeepSpeed ZeRO-2 in 6 bullets.",
    "Write a short troubleshooting checklist for CUDA OOM during decoding."
]

def gpu_mem():
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() / (1024**2)
    reserved = torch.cuda.memory_reserved() / (1024**2)
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    return {
        "allocated_mib": round(allocated, 2),
        "reserved_mib": round(reserved, 2),
        "peak_allocated_mib": round(peak, 2),
    }

def timed_generate(model, tokenizer, prompt, max_new_tokens=128):
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Generate
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )

    torch.cuda.synchronize()
    t1 = time.perf_counter()

    # Token accounting
    in_len = inputs["input_ids"].shape[-1]
    out_len = out.shape[-1]
    new_tokens = max(0, out_len - in_len)

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return {
        "e2e_ms": (t1 - t0) * 1000.0,
        "input_tokens": int(in_len),
        "output_tokens": int(out_len),
        "new_tokens": int(new_tokens),
        "text_preview": text[:180].replace("\n", " "),
    }

def main(iters=12, warmup=2, max_new_tokens=128):
    assert torch.cuda.is_available(), "CUDA not available"
    torch.cuda.reset_peak_memory_stats()

    # Load
    load_t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        device_map="auto",
    )
    model.eval()
    torch.cuda.synchronize()
    load_t1 = time.perf_counter()

    results = []
    # warmup
    for _ in range(warmup):
        _ = timed_generate(model, tokenizer, PROMPTS[0], max_new_tokens=max_new_tokens)

    torch.cuda.reset_peak_memory_stats()

    for i in range(iters):
        prompt = PROMPTS[i % len(PROMPTS)]
        r = timed_generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        results.append(r)

    e2e = [r["e2e_ms"] for r in results]
    toks = [r["new_tokens"] for r in results]
    tps = [
        (r["new_tokens"] / (r["e2e_ms"] / 1000.0)) if r["e2e_ms"] > 0 else 0.0
        for r in results
    ]

    report = {
        "target": "local_hf_fp16",
        "model_id": MODEL_ID,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "fp16",
        "max_new_tokens": max_new_tokens,
        "iters": iters,
        "warmup": warmup,
        "load_time_s": round(load_t1 - load_t0, 3),
        "latency_ms": {
            "p50": round(statistics.median(e2e), 2),
            "p95": round(float(torch.tensor(e2e).kthvalue(max(1, int(0.95 * len(e2e)))).values), 2),
            "mean": round(statistics.mean(e2e), 2),
            "min": round(min(e2e), 2),
            "max": round(max(e2e), 2),
        },
        "decode_tokens_per_s": {
            "mean": round(statistics.mean(tps), 3),
            "p50": round(statistics.median(tps), 3),
        },
        "new_tokens": {
            "mean": round(statistics.mean(toks), 2),
            "min": int(min(toks)),
            "max": int(max(toks)),
        },
        "gpu_mem_mib": gpu_mem(),
        "samples": results[:3],
    }

    run_path = RUNS_DIR / f"local_hf_fp16_{int(time.time())}.json"
    run_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {run_path}")

if __name__ == "__main__":
    main()
