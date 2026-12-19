import argparse
import json
import time
from pathlib import Path

from pyspark.sql import functions as F
from pyspark.ml.feature import FeatureHasher
from pyspark.ml.classification import LogisticRegressionModel
from pyspark.ml.functions import vector_to_array

from spark_config import create_spark

parser = argparse.ArgumentParser()
parser.add_argument("--pause-ui", action="store_true")
args = parser.parse_args()

TRAIN_SIZE = 20_000_000
TEST_SIZE = 500_000
DEMO_SIZE = 1000

print("=" * 72)
print("SCALABLE CLICK-THROUGH RATE PREDICTION")
print("EECS6893E - FINAL PROJECT LIVE DEMO")
print("=" * 72)

spark = create_spark("CTR Prediction - Live Demo")

overall_start = time.perf_counter()

# -------------------------------------------------
# 1. Load trained model and feature transformer
# -------------------------------------------------

print("\n[1/4] LOADING TRAINED SPARK MODEL", flush=True)

load_start = time.perf_counter()

hasher = FeatureHasher.load("models/feature_hasher")

model = LogisticRegressionModel.load(
    f"models/lr_{TRAIN_SIZE}"
)

experiment = json.loads(
    Path(f"results/experiment_{TRAIN_SIZE}.json").read_text()
)

print(f"Training Records: {TRAIN_SIZE:,}")
print(f"Hash Dimensions: {hasher.getNumFeatures():,}")
print(f"Test ROC-AUC: {experiment['roc_auc']:.6f}")
print(f"Test PR-AUC: {experiment['pr_auc']:.6f}")
print(f"Test Log Loss: {experiment['log_loss']:.6f}")
print(
    f"Model Loading Runtime: "
    f"{time.perf_counter() - load_start:.2f}s"
)

# -------------------------------------------------
# 2. Reconstruct held-out test set
# -------------------------------------------------

print("\n[2/4] SELECTING HELD-OUT TEST RECORDS", flush=True)

df = spark.read.parquet("data/processed/cleaned")

test_pool = df.filter(
    F.col("split_bucket").between(0, 2)
)

bucket_counts = {
    int(row["split_bucket"]): int(row["count"])
    for row in test_pool.groupBy("split_bucket").count().collect()
}

cumulative = 0
test = None

for bucket in range(3):

    count = bucket_counts.get(bucket, 0)

    if cumulative + count >= TEST_SIZE:

        remaining = TEST_SIZE - cumulative

        boundary = (
            test_pool
            .filter(F.col("split_bucket") == bucket)
            .orderBy("split_key")
            .limit(remaining)
        )

        if bucket == 0:
            test = boundary
        else:
            earlier = test_pool.filter(
                F.col("split_bucket") < bucket
            )
            test = earlier.unionByName(boundary)

        break

    cumulative += count

assert test is not None

demo = (
    test.orderBy("split_key")
    .limit(DEMO_SIZE)
    .cache()
)

assert demo.count() == DEMO_SIZE

print(f"Fixed Evaluation Set: {TEST_SIZE:,}")
print(f"Demo Batch: {DEMO_SIZE:,} records")
print("Training and test buckets are disjoint.")

# -------------------------------------------------
# 3. Execute live inference
# -------------------------------------------------

print("\n[3/4] EXECUTING LIVE SPARK INFERENCE", flush=True)

inference_start = time.perf_counter()

predictions = (
    model.transform(hasher.transform(demo))
    .select(
        "split_key",
        "label",
        vector_to_array("probability")[1].alias(
            "predicted_ctr"
        )
    )
    .cache()
)

stats = predictions.agg(
    F.count("*").alias("n"),
    F.avg("label").alias("actual_ctr"),
    F.avg("predicted_ctr").alias("mean_predicted_ctr"),
    F.min("predicted_ctr").alias("min_probability"),
    F.max("predicted_ctr").alias("max_probability")
).first()

inference_elapsed = (
    time.perf_counter() - inference_start
)

print(f"Predictions Generated: {stats['n']:,}")
print(f"Inference Runtime: {inference_elapsed:.3f}s")
print(f"Actual Batch CTR: {stats['actual_ctr'] * 100:.4f}%")
print(
    f"Mean Predicted CTR: "
    f"{stats['mean_predicted_ctr'] * 100:.4f}%"
)

# -------------------------------------------------
# 4. Display predictions
# -------------------------------------------------

print("\n[4/4] PREDICTION RESULTS", flush=True)

display = predictions.select(
    F.col("label").cast("int").alias("actual_click"),
    F.round(
        F.col("predicted_ctr") * 100, 4
    ).alias("predicted_ctr_pct"),
    "predicted_ctr"
)

print("\nTOP 10 RECORDS BY PREDICTED CTR")

(
    display.orderBy(F.desc("predicted_ctr"))
    .drop("predicted_ctr")
    .show(10, truncate=False)
)

print("\nEXAMPLES OF ACTUAL CLICK EVENTS")

(
    display.filter(F.col("actual_click") == 1)
    .orderBy(F.desc("predicted_ctr"))
    .drop("predicted_ctr")
    .show(5, truncate=False)
)

print("\nEXAMPLES OF NON-CLICK EVENTS")

(
    display.filter(F.col("actual_click") == 0)
    .orderBy(F.asc("predicted_ctr"))
    .drop("predicted_ctr")
    .show(5, truncate=False)
)

print("=" * 72)
print("LIVE DEMO SUMMARY")
print("=" * 72)
print(f"Model Training Records: {TRAIN_SIZE:,}")
print(f"Live Predictions: {stats['n']:,}")
print(f"Test ROC-AUC: {experiment['roc_auc']:.6f}")
print(f"Inference Runtime: {inference_elapsed:.3f}s")
print(
    f"Total Demo Runtime: "
    f"{time.perf_counter() - overall_start:.2f}s"
)
print(f"Spark UI: {spark.sparkContext.uiWebUrl}")
print("STATUS: LIVE CTR PREDICTION COMPLETED")
print("=" * 72)

if args.pause_ui:
    input("\nPress Enter after capturing screenshots...")

predictions.unpersist()
demo.unpersist()

spark.stop()
