import os, time, json, statistics
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

RUNS_DIR = Path("results/runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
DTYPE = torch.float16

def gpu_mem():
    torch.cuda.synchronize()
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
    }

def make_prompt(token_count: int) -> str:
    # deterministic synthetic prompt: avoids “benchmark looks like a demo”
    base = "You are an inference profiler. Output only: OK.\n"
    filler = " token"
    # We'll let tokenizer decide exact tokenization; we target approximate length.
    return base + (filler * token_count)

@torch.inference_mode()
def prefill(model, input_ids, attention_mask):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0

@torch.inference_mode()
def decode(model, tokenizer, prompt: str, max_new_tokens: int):
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Prefill
    pf_ms = prefill(model, inputs["input_ids"], inputs.get("attention_mask"))

    # Decode (generate)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    in_len = inputs["input_ids"].shape[-1]
    out_len = out.shape[-1]
    new_tokens = max(0, out_len - in_len)

    e2e_ms = (t1 - t0) * 1000.0
    # Approx decode time = e2e - prefill (rough, but useful)
    decode_ms = max(0.0, e2e_ms - pf_ms)
    tok_s = (new_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

    return {
        "input_tokens": int(in_len),
        "new_tokens": int(new_tokens),
        "prefill_ms": pf_ms,
        "e2e_ms": e2e_ms,
        "decode_ms": decode_ms,
        "decode_tok_s": tok_s,
    }

def main(iters=8, warmup=1, max_new_tokens=128, prompt_sizes=(128, 512, 1024, 2048)):
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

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

    # Warmup
    _ = decode(model, tokenizer, make_prompt(128), max_new_tokens)

    sweeps = []
    for ps in prompt_sizes:
        torch.cuda.reset_peak_memory_stats()
        results = []
        for _ in range(iters):
            results.append(decode(model, tokenizer, make_prompt(ps), max_new_tokens))

        prefill = [r["prefill_ms"] for r in results]
        tok_s = [r["decode_tok_s"] for r in results]
        e2e = [r["e2e_ms"] for r in results]

        sweeps.append({
            "prompt_target_tokens": ps,
            "input_tokens_actual_p50": int(statistics.median([r["input_tokens"] for r in results])),
            "prefill_ms": {
                "p50": round(statistics.median(prefill), 2),
                "mean": round(statistics.mean(prefill), 2),
            },
            "decode_tok_s": {
                "p50": round(statistics.median(tok_s), 3),
                "mean": round(statistics.mean(tok_s), 3),
            },
            "e2e_ms": {
                "p50": round(statistics.median(e2e), 2),
                "mean": round(statistics.mean(e2e), 2),
            },
            "gpu_mem_mib": gpu_mem(),
        })

    report = {
        "target": "local_hf_fp16_v2",
        "model_id": MODEL_ID,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "fp16",
        "max_new_tokens": max_new_tokens,
        "iters": iters,
        "load_time_s": round(load_t1 - load_t0, 3),
        "sweeps": sweeps,
    }

    out = RUNS_DIR / f"local_hf_fp16_v2_{int(time.time())}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
