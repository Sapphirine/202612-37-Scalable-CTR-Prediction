import json
import time
from pathlib import Path

from pyspark.sql import functions as F

from spark_config import create_spark

spark = create_spark("CTR Prediction - Exploratory Data Analysis")

numeric_cols = [
    f"integer_feature_{i}" for i in range(1, 14)
]

categorical_cols = [
    f"categorical_feature_{i}" for i in range(1, 27)
]

feature_cols = numeric_cols + categorical_cols

start = time.perf_counter()

df = spark.read.parquet("data/raw/*.parquet")

print("=" * 70, flush=True)
print("CRITEO CLICK LOGS - EXPLORATORY DATA ANALYSIS", flush=True)
print("=" * 70, flush=True)

print(f"Spark Version: {spark.version}")
print(f"Spark Master: {spark.sparkContext.master}")
print(f"Input Partitions: {df.rdd.getNumPartitions()}")
print(f"Number of Columns: {len(df.columns)}")

# -------------------------------------------------
# 1. Record count and label distribution
# -------------------------------------------------

print("\n[1/4] LABEL DISTRIBUTION", flush=True)

label_start = time.perf_counter()

label_rows = (
    df.groupBy("label")
    .count()
    .orderBy("label")
    .collect()
)

total_rows = sum(row["count"] for row in label_rows)

label_counts = {
    str(row["label"]): row["count"]
    for row in label_rows
}

clicks = label_counts.get("1", 0)
non_clicks = label_counts.get("0", 0)
invalid_labels = total_rows - clicks - non_clicks

ctr = clicks / (clicks + non_clicks)

print(f"Total Records: {total_rows:,}")
print(f"Non-clicks (0): {non_clicks:,}")
print(f"Clicks (1): {clicks:,}")
print(f"Invalid Labels: {invalid_labels:,}")
print(f"Overall CTR: {ctr:.6f} ({ctr * 100:.4f}%)")
print(
    f"Label Analysis Runtime: "
    f"{time.perf_counter() - label_start:.2f} seconds"
)

# -------------------------------------------------
# 2. Missing values
# -------------------------------------------------

print("\n[2/4] MISSING VALUE ANALYSIS", flush=True)

missing_exprs = []

for c in feature_cols:
    condition = F.col(c).isNull()

    if c in categorical_cols:
        condition = condition | (F.trim(F.col(c)) == "")

    missing_exprs.append(
        F.sum(
            F.when(condition, 1).otherwise(0)
        ).alias(c)
    )

missing = df.agg(*missing_exprs).first().asDict()

missing_summary = []

for c in feature_cols:
    count = int(missing[c] or 0)

    missing_summary.append({
        "feature": c,
        "missing_count": count,
        "missing_pct": count / total_rows * 100
    })

missing_summary.sort(
    key=lambda x: x["missing_pct"],
    reverse=True
)

print(f"{'Feature':28s} {'Missing Count':>15s} {'Missing %':>12s}")

for item in missing_summary:
    print(
        f"{item['feature']:28s} "
        f"{item['missing_count']:15,} "
        f"{item['missing_pct']:11.4f}%"
    )

# -------------------------------------------------
# 3. Numerical feature statistics
# -------------------------------------------------

print("\n[3/4] NUMERICAL FEATURE STATISTICS", flush=True)

numeric_exprs = []

for c in numeric_cols:
    numeric_exprs.extend([
        F.min(c).alias(f"{c}_min"),
        F.max(c).alias(f"{c}_max"),
        F.avg(c).alias(f"{c}_mean"),
        F.stddev(c).alias(f"{c}_stddev"),
        F.skewness(c).alias(f"{c}_skewness")
    ])

stats = df.agg(*numeric_exprs).first().asDict()

numeric_summary = []

for c in numeric_cols:
    item = {
        "feature": c,
        "min": stats[f"{c}_min"],
        "max": stats[f"{c}_max"],
        "mean": stats[f"{c}_mean"],
        "stddev": stats[f"{c}_stddev"],
        "skewness": stats[f"{c}_skewness"]
    }

    numeric_summary.append(item)

print(
    f"{'Feature':22s} "
    f"{'Min':>12s} "
    f"{'Max':>12s} "
    f"{'Mean':>14s} "
    f"{'Skewness':>12s}"
)

def fmt(value, decimals=2):
    if value is None:
        return "NA"
    return f"{value:,.{decimals}f}"

for item in numeric_summary:
    print(
        f"{item['feature']:22s} "
        f"{fmt(item['min'], 0):>12s} "
        f"{fmt(item['max'], 0):>12s} "
        f"{fmt(item['mean']):>14s} "
        f"{fmt(item['skewness']):>12s}"
    )

# -------------------------------------------------
# 4. Approximate categorical cardinality
# -------------------------------------------------

print("\n[4/4] CATEGORICAL CARDINALITY", flush=True)

cardinality = df.agg(*[
    F.approx_count_distinct(c, rsd=0.05).alias(c)
    for c in categorical_cols
]).first().asDict()

cardinality_summary = sorted(
    [
        {
            "feature": c,
            "approx_distinct_values": int(cardinality[c])
        }
        for c in categorical_cols
    ],
    key=lambda x: x["approx_distinct_values"],
    reverse=True
)

print(f"{'Feature':28s} {'Approx. Distinct Values':>25s}")

for item in cardinality_summary:
    print(
        f"{item['feature']:28s} "
        f"{item['approx_distinct_values']:25,}"
    )

# -------------------------------------------------
# Save results
# -------------------------------------------------

elapsed = time.perf_counter() - start

summary = {
    "total_records": total_rows,
    "total_columns": len(df.columns),
    "clicks": clicks,
    "non_clicks": non_clicks,
    "invalid_labels": invalid_labels,
    "overall_ctr": ctr,
    "missing_values": missing_summary,
    "numerical_statistics": numeric_summary,
    "categorical_cardinality": cardinality_summary,
    "eda_runtime_seconds": elapsed
}

Path("results").mkdir(exist_ok=True)

with open("results/eda_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("EDA SUMMARY")
print("=" * 70)
print(f"Total Records: {total_rows:,}")
print(f"Overall CTR: {ctr * 100:.4f}%")
print(f"Invalid Labels: {invalid_labels:,}")

print(
    "Highest Missing Rate: "
    f"{missing_summary[0]['feature']} "
    f"({missing_summary[0]['missing_pct']:.4f}%)"
)

print(
    "Highest Approx. Cardinality: "
    f"{cardinality_summary[0]['feature']} "
    f"({cardinality_summary[0]['approx_distinct_values']:,})"
)

print(f"Total EDA Runtime: {elapsed:.2f} seconds")
print("Results Saved: results/eda_summary.json")
print("STATUS: EDA COMPLETED")
print("=" * 70)

spark.stop()
