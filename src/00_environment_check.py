import sys
import platform
import time
import psutil

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

start = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("CTR Prediction - Environment Check")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.ui.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n" + "=" * 60)
print("CTR PREDICTION PROJECT - ENVIRONMENT CHECK")
print("=" * 60)

print(f"Python Version: {sys.version.split()[0]}")
print(f"Spark Version: {spark.version}")
print(f"Architecture: {platform.machine()}")
print(f"Logical CPU Cores: {psutil.cpu_count()}")
print(f"Physical RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")
print(f"Spark Master: {spark.sparkContext.master}")
print(f"Default Parallelism: {spark.sparkContext.defaultParallelism}")
print(f"Driver Memory: {spark.sparkContext.getConf().get('spark.driver.memory')}")

print("\nRunning distributed-style local processing test...")

df = spark.range(1_000_000)

df.agg(
    F.count("*").alias("record_count"),
    F.sum("id").alias("sum_id"),
    F.avg("id").alias("mean_id")
).show(truncate=False)

elapsed = time.perf_counter() - start

print(f"Total Test Runtime: {elapsed:.2f} seconds")
print("Spark UI:", spark.sparkContext.uiWebUrl)
print("STATUS: SPARK ENVIRONMENT CHECK PASSED")
print("=" * 60)

spark.stop()
