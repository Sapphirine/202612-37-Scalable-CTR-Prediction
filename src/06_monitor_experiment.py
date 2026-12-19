import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

parser = argparse.ArgumentParser()
parser.add_argument("--train-size", type=int, required=True)
args = parser.parse_args()

size = args.train_size

command = [
    sys.executable,
    "-u",
    "src/05_train_model.py",
    "--train-size",
    str(size)
]

print("=" * 70, flush=True)
print("CTR EXPERIMENT - RESOURCE MONITORING", flush=True)
print(f"Training Size: {size:,}", flush=True)
print("=" * 70, flush=True)

start = time.perf_counter()

process = subprocess.Popen(command)
root = psutil.Process(process.pid)

peak_rss = 0
samples = []

while process.poll() is None:
    try:
        processes = [root] + root.children(recursive=True)
        rss = 0

        for p in processes:
            try:
                rss += p.memory_info().rss
            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied
            ):
                pass

        peak_rss = max(peak_rss, rss)

        samples.append({
            "elapsed_seconds": time.perf_counter() - start,
            "rss_bytes": rss
        })

    except psutil.NoSuchProcess:
        pass

    time.sleep(0.5)

return_code = process.wait()
elapsed = time.perf_counter() - start

summary = {
    "training_records": size,
    "return_code": return_code,
    "wall_clock_seconds": elapsed,
    "peak_process_tree_rss_bytes": peak_rss,
    "peak_process_tree_rss_gib": peak_rss / 1024**3,
    "sampling_interval_seconds": 0.5,
    "number_of_samples": len(samples),
    "samples": samples
}

output = Path(f"results/resources_{size}.json")

with output.open("w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("RESOURCE MONITORING SUMMARY")
print("=" * 70)
print(f"Training Records: {size:,}")
print(f"Wall-clock Runtime: {elapsed:.2f}s")
print(f"Peak Process-tree RSS: {peak_rss / 1024**3:.3f} GiB")
print(f"Memory Samples: {len(samples):,}")
print(f"Exit Code: {return_code}")
print(f"Results Saved: {output}")

if return_code == 0:
    print("STATUS: MONITORED EXPERIMENT COMPLETED")
else:
    print("STATUS: EXPERIMENT FAILED")

print("=" * 70)

sys.exit(return_code)
