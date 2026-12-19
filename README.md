# Scalable Click-Through Rate Prediction Using Apache Spark

An empirical evaluation of predictive performance, computational
cost, and memory optimization for large-scale click-through rate
prediction using Apache Spark.

**Author:** Henry Lim  
**Institution:** Columbia University  
**Course:** EECS E6893 - Big Data Analytics, Fall 2026  
**Project ID:** 202612-37

## 1. Project Overview

This project investigates how increasing training data volume
affects the predictive performance and computational cost of
click-through rate (CTR) prediction.

An end-to-end Apache Spark pipeline was implemented for data
acquisition, exploratory data analysis, feature engineering,
logistic regression, model evaluation, resource monitoring,
and batch inference.

The experiments were conducted using up to 20 million training
records on a single Apple M1 Pro machine with 16 GB of memory.

The contribution is an empirical scalability evaluation and
a practical solution to a memory bottleneck, rather than
a new prediction algorithm.

## 2. Dataset

Data source: [Criteo 1TB Click Logs](https://huggingface.co/datasets/criteo/CriteoClickLogs)

| Property | Value |
|---|---:|
| Source dataset | Approximately 4.37 billion records |
| Selected date | February 15, 2015 |
| Downloaded Parquet files | 28 |
| Records processed | 21,420,068 |
| Downloaded data size | 1.245 GiB |
| Numerical features | 13 |
| Categorical features | 26 |
| Observed click-through rate | 3.2110% |

The original data are not included in this repository.
The download script and file manifests are provided to
support data acquisition and reproducibility.

## 3. System Architecture

```mermaid
flowchart TD
    A[Criteo Parquet Files] --> B[Data Acquisition]
    B --> C[Data Inspection and EDA]
    C --> D[Spark ETL]
    D --> E[Feature Hashing]
    E --> F[Spark MLlib Logistic Regression]
    F --> G[Model Evaluation]
    F --> H[Resource Monitoring]
    G --> I[Results and Visualizations]
    H --> I
    F --> J[Batch Inference Demo]
```

The pipeline uses numerical transformations, missing-value
indicators, categorical missing-value handling, and feature
hashing into 262,144 dimensions.

An identical held-out test set of 500,000 records is used
across the five training sizes.

## 4. Experimental Results

| Training Records | ROC-AUC | PR-AUC | Log Loss | Runtime (s) |
|---:|---:|---:|---:|---:|
| 100,000 | 0.6068 | 0.0501 | 0.1841 | 26.52 |
| 1,000,000 | 0.6494 | 0.0641 | 0.1613 | 33.22 |
| 5,000,000 | 0.7056 | 0.0876 | 0.1390 | 130.36 |
| 10,000,000 | 0.7302 | 0.1019 | 0.1326 | 300.41 |
| 20,000,000 | 0.7501 | 0.1161 | 0.1290 | 650.03 |

The largest successful experiment achieved:

- ROC-AUC of 0.7501.
- PR-AUC of 0.1161.
- A 9.82% reduction in log loss relative to the constant CTR baseline.
- Successful training on 20 million records using disk-only
  persistence.

![ROC-AUC by training size](figures/01_roc_auc.png)

![Computational cost and predictive performance](figures/09_performance_cost_tradeoff.png)

## 5. Memory Optimization

The initial 20-million-record experiment failed with an
out-of-memory error using MEMORY_AND_DISK persistence.

Changing the training-feature persistence policy to DISK_ONLY
allowed the experiment to complete without changing the model
hyperparameters.

| Configuration | Outcome | Observed Peak RSS |
|---|---|---:|
| MEMORY_AND_DISK | Out of memory | 6.264 GiB |
| DISK_ONLY | Completed | 4.238 GiB |

The observed peak process-tree RSS was 32.34% lower in the
successful run. This comparison involves a failed run and a
completed run, not two equivalent completed workloads.

![Memory optimization](figures/07_memory_optimization.png)

## 6. Software and Hardware

- Python 3.12.16
- Apache Spark / PySpark 4.0.1
- Java 21
- Spark MLlib
- NumPy, pandas, PyArrow, Matplotlib, and psutil
- Apache Parquet with Snappy compression
- macOS, Apple M1 Pro, 10 logical CPU cores, 16 GB RAM

All experiments were performed using Spark local mode.

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/Sapphirine/202612-37-Scalable-CTR-Prediction.git
cd 202612-37-Scalable-CTR-Prediction
```

Create and activate a Python environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, configure Java and Spark:

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 21)
export PYSPARK_PYTHON="$PWD/.venv/bin/python"
export PYSPARK_DRIVER_PYTHON="$PWD/.venv/bin/python"
export SPARK_LOCAL_IP=127.0.0.1
```

Java 21, Python 3.12, and curl must be installed separately.

## 8. Reproducibility

Run all commands from the repository root.

### Environment check and data acquisition

```bash
python src/00_environment_check.py
python src/02_download_data.py --files 28
python src/01_data_inspection.py
```

### Exploratory data analysis and ETL

```bash
python src/03_eda.py
python src/04_etl.py
```

### Model training and resource monitoring

```bash
python src/05_train_model.py --train-size 100000
python src/06_monitor_experiment.py --train-size 1000000
python src/06_monitor_experiment.py --train-size 5000000
python src/06_monitor_experiment.py --train-size 10000000
python src/06_monitor_experiment.py --train-size 20000000
```

### Results integration and visualization

```bash
python src/07_summarize_results.py
```

The archived failed 20-million-record run is preserved in
`results/resources_20000000_oom.json` for comparison.
The current training implementation uses DISK_ONLY persistence
at 20 million records.

### Batch inference demonstration

After training the 20-million-record model:

```bash
python src/08_live_demo.py --pause-ui
```

The live Spark UI is available at http://localhost:4040 while
the Spark application is running.

Rerunning experiments may overwrite generated results and
figures. Use a separate clone to preserve the archived results.
Runtime and memory measurements may vary across machines.

## 9. Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── 00_environment_check.py
│   ├── 01_data_inspection.py
│   ├── 02_download_data.py
│   ├── 03_eda.py
│   ├── 04_etl.py
│   ├── 05_train_model.py
│   ├── 06_monitor_experiment.py
│   ├── 07_summarize_results.py
│   ├── 08_live_demo.py
│   └── spark_config.py
├── results/
├── figures/
├── logs/
└── docs/
```

## 10. Limitations and Future Work

- Experiments were conducted in local Spark mode rather than
  on a multi-node cluster.
- The selected data represent one day of the full dataset.
- Each training size was evaluated in one successful run.
- Only logistic regression was evaluated.
- Future work includes temporal validation, repeated
  benchmarks, alternative prediction models, and
  distributed cluster experiments.

## 11. Project Materials

- [Final Project Report](docs/final_report.pdf)
- [Final Presentation](docs/presentation.pdf)
- [Final Project Presentation Video](https://youtu.be/IFneeu0LxEk)

## References

- [Criteo Click Logs Dataset](https://huggingface.co/datasets/criteo/CriteoClickLogs)
- [Apache Spark](https://spark.apache.org/)
- [Spark MLlib](https://spark.apache.org/mllib/)
- [EECS E6893: Big Data Analytics](https://www.ee.columbia.edu/~cylin/course/bigdata/)
