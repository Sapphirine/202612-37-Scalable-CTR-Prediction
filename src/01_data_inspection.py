import json
from pathlib import Path
import pyarrow.parquet as pq

files = sorted(Path("data/raw").glob("*.parquet"))

if not files:
    raise RuntimeError("No Parquet files found.")

with open("logs/downloaded_files.json") as f:
    manifest = json.load(f)

expected = {
    Path(item["path"]).name: item["size"]
    for item in manifest
}

print("=" * 65)
print("CRITEO 1TB CLICK LOGS - DATA INSPECTION")
print("=" * 65)

total_rows = 0
total_bytes = 0
reference_schema = pq.ParquetFile(files[0]).schema_arrow
file_details = []

for i, path in enumerate(files, 1):
    pf = pq.ParquetFile(path)
    rows = pf.metadata.num_rows
    size = path.stat().st_size

    assert size == expected[path.name], "File size mismatch"
    assert pf.schema_arrow.equals(reference_schema), "Schema mismatch"

    total_rows += rows
    total_bytes += size

    file_details.append({
        "file": path.name,
        "rows": rows,
        "bytes": size
    })

    print(
        f"File {i}: {rows:>12,} records | "
        f"{size / 1024**2:.2f} MiB | VERIFIED"
    )

print("-" * 65)
print(f"Total Files: {len(files)}")
print(f"Total Records: {total_rows:,}")
print(f"Total Size: {total_bytes / 1024**2:.2f} MiB")
print(f"Total Columns: {len(reference_schema)}")

print("\nDATASET SCHEMA")
for field in reference_schema:
    print(f"{field.name:20s} {field.type}")

summary = {
    "dataset": "Criteo 1TB Click Logs",
    "date_partition": "2015-02-15",
    "total_files": len(files),
    "total_records": total_rows,
    "total_bytes": total_bytes,
    "total_columns": len(reference_schema),
    "schema": [
        {"name": field.name, "type": str(field.type)}
        for field in reference_schema
    ],
    "files": file_details
}

Path("results").mkdir(exist_ok=True)

with open("results/data_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSTATUS: DATA INSPECTION PASSED")
print("=" * 65)
