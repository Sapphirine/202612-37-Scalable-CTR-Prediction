import json
import time
from pathlib import Path

from pyspark.sql import functions as F
from spark_config import create_spark

spark = create_spark("CTR Prediction - ETL Pipeline")

numeric_cols = [
    f"integer_feature_{i}" for i in range(1, 14)
]

categorical_cols = [
    f"categorical_feature_{i}" for i in range(1, 27)
]

seed = 6893
output_path = "data/processed/cleaned"

print("=" * 70, flush=True)
print("CRITEO CLICK LOGS - SPARK ETL PIPELINE", flush=True)
print("=" * 70, flush=True)

start = time.perf_counter()

df = spark.read.parquet("data/raw/*.parquet")

print("[1/4] Raw data loaded", flush=True)

df = df.filter(F.col("label").isin(0, 1))

expressions = [
    F.col("label").cast("double").alias("label")
]

for c in numeric_cols:
    x = F.col(c).cast("double")

    expressions.append(
        F.when(x.isNull(), 1.0)
        .otherwise(0.0)
        .alias(f"{c}_missing")
    )

    expressions.append(
        F.coalesce(
            F.signum(x) * F.log1p(F.abs(x)),
            F.lit(0.0)
        ).alias(c)
    )

for c in categorical_cols:
    expressions.append(
        F.when(
            F.col(c).isNull() |
            (F.trim(F.col(c)) == ""),
            F.lit("__MISSING__")
        )
        .otherwise(F.concat(F.lit("v:"), F.col(c)))
        .alias(c)
    )

cleaned = df.select(*expressions)

print("[2/4] Feature transformations defined", flush=True)

cleaned = (
    cleaned
    .withColumn("split_key", F.rand(seed))
    .withColumn(
        "split_bucket",
        F.floor(F.col("split_key") * 100).cast("int")
    )
)

print("[3/4] Writing processed Parquet dataset", flush=True)

(
    cleaned
    .repartition(100, "split_bucket")
    .write
    .mode("overwrite")
    .partitionBy("split_bucket")
    .parquet(output_path)
)

etl_elapsed = time.perf_counter() - start

print("[4/4] Validating processed dataset", flush=True)

validation_start = time.perf_counter()

processed = spark.read.parquet(output_path)

total_rows = processed.count()

feature_columns = [
    c for c in processed.columns
    if c not in ["label", "split_key", "split_bucket"]
]

null_exprs = [
    F.sum(
        F.when(F.col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in feature_columns
]

null_counts = processed.agg(*null_exprs).first().asDict()

total_nulls = sum(int(v or 0) for v in null_counts.values())

assert total_rows == 21_420_068, "Record count mismatch"
assert total_nulls == 0, "Unexpected missing values"

output_bytes = sum(
    p.stat().st_size
    for p in Path(output_path).rglob("*.parquet")
)

throughput = total_rows / etl_elapsed

validation_elapsed = time.perf_counter() - validation_start

summary = {
    "total_records": total_rows,
    "original_features": 39,
    "processed_features": len(feature_columns),
    "numerical_features": 13,
    "missing_indicators": 13,
    "categorical_features": 26,
    "remaining_null_values": total_nulls,
    "output_bytes": output_bytes,
    "etl_runtime_seconds": etl_elapsed,
    "validation_runtime_seconds": validation_elapsed,
    "etl_throughput_records_per_second": throughput,
    "random_seed": seed,
    "split_buckets": 100,
    "output_path": output_path
}

with open("results/etl_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("ETL PIPELINE SUMMARY")
print("=" * 70)

print(f"Input Records: {total_rows:,}")
print(f"Output Records: {total_rows:,}")
print("Original Features: 39")
print(f"Processed Features: {len(feature_columns)}")
print("Numerical Features: 13")
print("Missing Indicators: 13")
print("Categorical Features: 26")
print(f"Remaining Null Values: {total_nulls:,}")
print(f"Output Size: {output_bytes / 1024**3:.3f} GiB")
print(f"ETL Runtime: {etl_elapsed:.2f} seconds")
print(f"Validation Runtime: {validation_elapsed:.2f} seconds")
print(f"ETL Throughput: {throughput:,.0f} records/sec")
print(f"Output Path: {output_path}")
print("STATUS: ETL PIPELINE COMPLETED")
print("=" * 70)

spark.stop()
