import json, platform, subprocess, os, time, sys

def run(cmd):
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, shell=isinstance(cmd, str))
        return out.strip()
    except Exception as e:
        return f"ERROR: {e}"

def main():
    data = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "os": {
            "platform": platform.platform(),
            "release": platform.release(),
        },
        "gpu": {
            "nvidia_smi_full": run("nvidia-smi"),
            "driver_version": run('nvidia-smi --query-gpu=driver_version --format=csv,noheader'),
            "gpu_name": run('nvidia-smi --query-gpu=name --format=csv,noheader'),
            "vram_mib": run('nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits'),
        },
        "cuda_toolkit": {
            "nvcc_version": run("nvcc --version"),
        }
    }

    os.makedirs("results", exist_ok=True)
    with open(r"results\env_fingerprint.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(r"Wrote results\env_fingerprint.json")

if __name__ == "__main__":
    main()
