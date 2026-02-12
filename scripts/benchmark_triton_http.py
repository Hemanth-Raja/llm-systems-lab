import time, json, os, statistics
from pathlib import Path
import numpy as np
import tritonclient.http as httpclient

RUNS_DIR = Path("results/runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = os.environ.get("TRITON_MODEL", "mistral7b_python")
URL = os.environ.get("TRITON_URL", "127.0.0.1:8000")

PROMPTS = [
    "Explain Triton dynamic batching in 5 bullet points.",
    "Summarize FSDP vs DeepSpeed ZeRO-2 in 6 bullets.",
    "Write a short troubleshooting checklist for CUDA OOM during decoding."
]

def infer(client, prompt: str):
    inp = httpclient.InferInput("PROMPT", [1, 1], "BYTES")
    inp.set_data_from_numpy(np.array([[prompt.encode("utf-8")]], dtype=object))
    out = httpclient.InferRequestedOutput("TEXT")

    t0 = time.perf_counter()
    res = client.infer(model_name=MODEL_NAME, inputs=[inp], outputs=[out])
    t1 = time.perf_counter()

    text = res.as_numpy("TEXT")[0][0].decode("utf-8")
    return (t1 - t0) * 1000.0, text[:180].replace("\n", " ")

def main(iters=20, warmup=3):
    client = httpclient.InferenceServerClient(url=URL, verbose=False)

    assert client.is_server_live(), "server not live"
    assert client.is_server_ready(), "server not ready"
    assert client.is_model_ready(MODEL_NAME), f"model not ready: {MODEL_NAME}"

    for _ in range(warmup):
        infer(client, PROMPTS[0])

    lat = []
    samples = []
    for i in range(iters):
        prompt = PROMPTS[i % len(PROMPTS)]
        ms, preview = infer(client, prompt)
        lat.append(ms)
        if len(samples) < 3:
            samples.append({"e2e_ms": ms, "text_preview": preview})

    report = {
        "target": "triton_http_fp16_python_backend",
        "triton_url": URL,
        "model": MODEL_NAME,
        "iters": iters,
        "warmup": warmup,
        "latency_ms": {
            "p50": round(statistics.median(lat), 2),
            "p95": round(sorted(lat)[int(0.95 * (len(lat)-1))], 2),
            "mean": round(statistics.mean(lat), 2),
            "min": round(min(lat), 2),
            "max": round(max(lat), 2),
        },
        "samples": samples,
        "note": "End-to-end request latency via Triton HTTP for Python backend. Decode tok/s is not measured because backend returns full text."
    }

    out = RUNS_DIR / f"triton_http_{int(time.time())}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
