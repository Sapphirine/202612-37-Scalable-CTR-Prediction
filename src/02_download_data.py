import json
import subprocess
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

parser = argparse.ArgumentParser()
parser.add_argument("--files", type=int, default=28)
args = parser.parse_args()

base = (
    "https://huggingface.co/datasets/"
    "criteo/CriteoClickLogs/resolve/main"
)

raw = Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)

with open("logs/criteo_file_manifest.json") as f:
    manifest = json.load(f)

available = sorted(
    [
        item for item in manifest
        if item["path"].endswith(".parquet")
        and 40_000_000 <= item["size"] <= 60_000_000
    ],
    key=lambda item: item["path"]
)

if len(available) < args.files:
    raise RuntimeError("Insufficient files in manifest.")

selected = available[:args.files]

def download(item):
    dest = raw / Path(item["path"]).name

    if dest.exists() and dest.stat().st_size == item["size"]:
        return f"EXISTS: {dest.name}"

    temp = dest.with_suffix(".parquet.tmp")

    subprocess.run(
        [
            "curl", "-fsSL",
            "--retry", "3",
            f"{base}/{item['path']}",
            "-o", str(temp)
        ],
        check=True
    )

    if temp.stat().st_size != item["size"]:
        raise RuntimeError(f"Size mismatch: {dest.name}")

    temp.replace(dest)

    return (
        f"VERIFIED: {dest.name} | "
        f"{dest.stat().st_size / 1024**2:.2f} MiB"
    )

print("=" * 65, flush=True)
print("CRITEO DATASET - DATA ACQUISITION", flush=True)
print(f"Target Files: {args.files}", flush=True)
print("=" * 65, flush=True)

with ThreadPoolExecutor(max_workers=4) as executor:
    for i, result in enumerate(
        executor.map(download, selected), 1
    ):
        print(
            f"[{i}/{len(selected)}] {result}",
            flush=True
        )

with open("logs/downloaded_files.json", "w") as f:
    json.dump(selected, f, indent=2)

print("=" * 65)
print(f"Total Files: {len(selected)}")
print(
    f"Total Size: "
    f"{sum(x['size'] for x in selected) / 1024**3:.3f} GiB"
)
print("STATUS: DATA ACQUISITION COMPLETED")
print("=" * 65)
