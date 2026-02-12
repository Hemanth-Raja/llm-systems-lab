import os, time, json, statistics, threading, queue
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

def do_one(client, prompt: str):
    inp = httpclient.InferInput("PROMPT", [1, 1], "BYTES")
    inp.set_data_from_numpy(np.array([[prompt.encode("utf-8")]], dtype=object))
    out = httpclient.InferRequestedOutput("TEXT")

    t0 = time.perf_counter()
    res = client.infer(model_name=MODEL_NAME, inputs=[inp], outputs=[out])
    t1 = time.perf_counter()
    _ = res.as_numpy("TEXT")[0][0]
    return (t1 - t0) * 1000.0

def worker(tid: int, tasks: "queue.Queue[str]", results: list, url: str):
    client = httpclient.InferenceServerClient(url=url, verbose=False)
    while True:
        prompt = tasks.get()
        if prompt is None:
            tasks.task_done()
            return
        ms = do_one(client, prompt)
        results.append(ms)
        tasks.task_done()

def run(concurrency: int, total_requests: int):
    tasks = queue.Queue()
    results = []
    threads = []
    for i in range(concurrency):
        t = threading.Thread(target=worker, args=(i, tasks, results, URL), daemon=True)
        t.start()
        threads.append(t)

    # Enqueue work
    for i in range(total_requests):
        tasks.put(PROMPTS[i % len(PROMPTS)])
    for _ in range(concurrency):
        tasks.put(None)

    t0 = time.perf_counter()
    tasks.join()
    t1 = time.perf_counter()

    dur_s = t1 - t0
    rps = total_requests / dur_s

    results_sorted = sorted(results)
    p50 = statistics.median(results_sorted)
    p95 = results_sorted[int(0.95 * (len(results_sorted)-1))]

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "wall_time_s": round(dur_s, 3),
        "throughput_rps": round(rps, 3),
        "latency_ms": {
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "mean": round(statistics.mean(results_sorted), 2),
            "min": round(min(results_sorted), 2),
            "max": round(max(results_sorted), 2),
        },
    }

def main():
    client = httpclient.InferenceServerClient(url=URL, verbose=False)
    assert client.is_server_ready() and client.is_model_ready(MODEL_NAME)

    sweeps = []
    for c in [1, 2, 4, 8]:
        sweeps.append(run(concurrency=c, total_requests=40))

    report = {
        "target": "triton_http_concurrency_sweep",
        "triton_url": URL,
        "model": MODEL_NAME,
        "sweeps": sweeps,
        "note": "This measures request-level RPS and latency under concurrent clients. Python backend; dynamic batching not explicitly enabled beyond Triton scheduler.",
    }

    out = RUNS_DIR / f"triton_concurrency_{int(time.time())}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
