import argparse
import json
import math
import time
from pathlib import Path

from pyspark.sql import functions as F
from pyspark import StorageLevel
from pyspark.ml.feature import FeatureHasher
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

from spark_config import create_spark

parser = argparse.ArgumentParser()
parser.add_argument("--train-size", type=int, default=100000)
parser.add_argument("--pause-ui", action="store_true")
args = parser.parse_args()

TRAIN_SIZE = args.train_size
TEST_SIZE = 500_000
HASH_DIM = 2 ** 18
MAX_ITER = 15
REG_PARAM = 0.01

spark = create_spark(
    f"CTR Prediction - Training {TRAIN_SIZE:,} Records"
)

numeric_cols = [
    f"integer_feature_{i}" for i in range(1, 14)
]

missing_cols = [
    f"{c}_missing" for c in numeric_cols
]

categorical_cols = [
    f"categorical_feature_{i}" for i in range(1, 27)
]

feature_cols = numeric_cols + missing_cols + categorical_cols

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("=" * 70, flush=True)
print("CRITEO CLICK LOGS - CTR PREDICTION", flush=True)
print("=" * 70, flush=True)
print(f"Training Size: {TRAIN_SIZE:,}")
print(f"Fixed Test Size: {TEST_SIZE:,}")
print(f"Hash Dimensions: {HASH_DIM:,}")
print(f"Max Iterations: {MAX_ITER}")
print(f"Regularization: {REG_PARAM}")
print(f"Spark UI: {spark.sparkContext.uiWebUrl}")

overall_start = time.perf_counter()

df = spark.read.parquet("data/processed/cleaned")

# -------------------------------------------------
# 1. Fixed test set and nested training sets
# -------------------------------------------------

print("\n[1/6] PREPARING DATA SPLITS", flush=True)

split_start = time.perf_counter()

bucket_rows = (
    df.groupBy("split_bucket")
    .count()
    .collect()
)

bucket_counts = {
    int(row["split_bucket"]): int(row["count"])
    for row in bucket_rows
}

def select_exact(start_bucket, end_bucket, target):
    cumulative = 0

    for bucket in range(start_bucket, end_bucket + 1):
        count = bucket_counts.get(bucket, 0)

        if cumulative + count >= target:
            remaining = target - cumulative

            boundary = (
                df.filter(F.col("split_bucket") == bucket)
                .orderBy("split_key")
                .limit(remaining)
            )

            if bucket == start_bucket:
                return boundary

            earlier = df.filter(
                (F.col("split_bucket") >= start_bucket) &
                (F.col("split_bucket") < bucket)
            )

            return earlier.unionByName(boundary)

        cumulative += count

    raise RuntimeError("Insufficient records for requested split.")

train = select_exact(3, 99, TRAIN_SIZE)
test = select_exact(0, 2, TEST_SIZE)

split_elapsed = time.perf_counter() - split_start

# -------------------------------------------------
# 2. Feature hashing
# -------------------------------------------------

print("\n[2/6] FEATURE HASHING", flush=True)

feature_start = time.perf_counter()

hasher = FeatureHasher(
    inputCols=feature_cols,
    outputCol="features",
    numFeatures=HASH_DIM,
    categoricalCols=categorical_cols
)

train_storage_level = (
    StorageLevel.DISK_ONLY
    if TRAIN_SIZE >= 20_000_000
    else StorageLevel.MEMORY_AND_DISK
)

print(
    f"Training Persistence: {train_storage_level}",
    flush=True
)

train_features = (
    hasher.transform(train)
    .select("label", "features")
    .persist(train_storage_level)
)

test_features = (
    hasher.transform(test)
    .select("label", "features")
    .persist(StorageLevel.MEMORY_AND_DISK)
)

train_stats = train_features.agg(
    F.count("*").alias("n"),
    F.avg("label").alias("ctr")
).first()

test_stats = test_features.agg(
    F.count("*").alias("n"),
    F.avg("label").alias("ctr")
).first()

assert train_stats["n"] == TRAIN_SIZE
assert test_stats["n"] == TEST_SIZE

train_ctr = float(train_stats["ctr"])
test_ctr = float(test_stats["ctr"])

feature_elapsed = time.perf_counter() - feature_start

print(f"Training Records: {train_stats['n']:,}")
print(f"Test Records: {test_stats['n']:,}")
print(f"Training CTR: {train_ctr * 100:.4f}%")
print(f"Test CTR: {test_ctr * 100:.4f}%")
print(f"Feature Preparation Runtime: {feature_elapsed:.2f}s")

# -------------------------------------------------
# 3. Constant CTR baseline
# -------------------------------------------------

print("\n[3/6] CONSTANT CTR BASELINE", flush=True)

epsilon = 1e-15
p = min(max(train_ctr, epsilon), 1 - epsilon)

baseline_logloss = -(
    test_ctr * math.log(p) +
    (1 - test_ctr) * math.log(1 - p)
)

print("Baseline ROC-AUC: 0.500000")
print(f"Baseline Log Loss: {baseline_logloss:.6f}")

# -------------------------------------------------
# 4. Logistic regression
# -------------------------------------------------

print("\n[4/6] TRAINING LOGISTIC REGRESSION", flush=True)

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=MAX_ITER,
    regParam=REG_PARAM,
    elasticNetParam=0.0,
    standardization=True,
    fitIntercept=True,
    tol=1e-6
)

train_start = time.perf_counter()

model = lr.fit(train_features)

train_elapsed = time.perf_counter() - train_start

iterations = model.summary.totalIterations

print(f"Training Runtime: {train_elapsed:.2f}s")
print(f"Optimizer Iterations: {iterations}")
print(
    f"Training Throughput: "
    f"{TRAIN_SIZE / train_elapsed:,.0f} records/sec"
)

train_features.unpersist()

# -------------------------------------------------
# 5. Evaluate on fixed test set
# -------------------------------------------------

print("\n[5/6] MODEL EVALUATION", flush=True)

eval_start = time.perf_counter()

predictions = (
    model.transform(test_features)
    .select(
        "label",
        "rawPrediction",
        "probability",
        "prediction"
    )
    .persist(StorageLevel.MEMORY_AND_DISK)
)

predictions.count()

roc_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

pr_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

roc_auc = roc_evaluator.evaluate(predictions)
pr_auc = pr_evaluator.evaluate(predictions)

probability = vector_to_array(F.col("probability"))[1]

clipped = F.greatest(
    F.lit(epsilon),
    F.least(F.lit(1 - epsilon), probability)
)

logloss = predictions.select(
    F.avg(
        -(
            F.col("label") * F.log(clipped) +
            (1 - F.col("label")) * F.log(1 - clipped)
        )
    ).alias("logloss")
).first()["logloss"]

eval_elapsed = time.perf_counter() - eval_start

improvement = (
    (baseline_logloss - logloss) /
    baseline_logloss * 100
)

print(f"ROC-AUC: {roc_auc:.6f}")
print(f"PR-AUC: {pr_auc:.6f}")
print(f"Log Loss: {logloss:.6f}")
print(f"Log Loss Improvement: {improvement:.2f}%")

print("\nSAMPLE PREDICTIONS")

predictions.select(
    "label",
    F.round(probability, 6).alias("predicted_ctr"),
    "prediction"
).show(10, truncate=False)

# -------------------------------------------------
# 6. Save model and experiment results
# -------------------------------------------------

print("\n[6/6] SAVING MODEL AND RESULTS", flush=True)

model_path = f"models/lr_{TRAIN_SIZE}"

model.write().overwrite().save(model_path)
hasher.write().overwrite().save("models/feature_hasher")

overall_elapsed = time.perf_counter() - overall_start

summary = {
    "training_records": TRAIN_SIZE,
    "test_records": TEST_SIZE,
    "training_ctr": train_ctr,
    "test_ctr": test_ctr,
    "hash_dimensions": HASH_DIM,
    "training_persistence": str(train_storage_level),
    "max_iterations": MAX_ITER,
    "optimizer_iterations": iterations,
    "reg_param": REG_PARAM,
    "baseline_roc_auc": 0.5,
    "baseline_log_loss": baseline_logloss,
    "roc_auc": roc_auc,
    "pr_auc": pr_auc,
    "log_loss": logloss,
    "log_loss_improvement_pct": improvement,
    "split_runtime_seconds": split_elapsed,
    "feature_runtime_seconds": feature_elapsed,
    "training_runtime_seconds": train_elapsed,
    "evaluation_runtime_seconds": eval_elapsed,
    "total_runtime_seconds": overall_elapsed,
    "training_throughput_records_per_second":
        TRAIN_SIZE / train_elapsed,
    "model_path": model_path
}

result_path = f"results/experiment_{TRAIN_SIZE}.json"

with open(result_path, "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("CTR PREDICTION - EXPERIMENT SUMMARY")
print("=" * 70)
print(f"Training Records: {TRAIN_SIZE:,}")
print(f"Test Records: {TEST_SIZE:,}")
print(f"Hash Dimensions: {HASH_DIM:,}")
print(f"Baseline ROC-AUC: 0.500000")
print(f"Model ROC-AUC: {roc_auc:.6f}")
print(f"Model PR-AUC: {pr_auc:.6f}")
print(f"Baseline Log Loss: {baseline_logloss:.6f}")
print(f"Model Log Loss: {logloss:.6f}")
print(f"Log Loss Improvement: {improvement:.2f}%")
print(f"Feature Runtime: {feature_elapsed:.2f}s")
print(f"Training Runtime: {train_elapsed:.2f}s")
print(f"Evaluation Runtime: {eval_elapsed:.2f}s")
print(f"Total Runtime: {overall_elapsed:.2f}s")
print(f"Model Saved: {model_path}")
print(f"Results Saved: {result_path}")
print("STATUS: CTR EXPERIMENT COMPLETED")
print("=" * 70)

predictions.unpersist()
test_features.unpersist()

if args.pause_ui:
    print(f"\nSpark UI: {spark.sparkContext.uiWebUrl}")
    input("Press Enter after capturing screenshots...")

spark.stop()
