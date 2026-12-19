import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

# -------------------------------------------------
# Configuration
# -------------------------------------------------

RESULTS = Path("results")
FIGURES = Path("figures")

FIGURES.mkdir(exist_ok=True)

SIZES = [100000, 1000000, 5000000, 10000000, 20000000]
LABELS = ["100K", "1M", "5M", "10M", "20M*"]

NAVY = "#17365D"
BLUE = "#4472C4"
TEAL = "#168C83"
GRAY = "#8A94A3"
RED = "#B94A48"
ORANGE = "#D9943D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.20,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
})

def read_json(path):
    return json.loads(path.read_text())

def save_figure(fig, name):
    for extension in ["png", "pdf"]:
        path = FIGURES / f"{name}.{extension}"
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15
        )

    plt.close(fig)
    print(f"SAVED: {name}.png / .pdf")

def add_note(fig, note):
    fig.text(
        0.5, 0.015, note,
        ha="center",
        fontsize=8.5,
        color="#555555"
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])

NOTE = (
    "*20M used DISK_ONLY training persistence; "
    "smaller runs used MEMORY_AND_DISK."
)

# -------------------------------------------------
# 1. Integrate experiment results
# -------------------------------------------------

print("=" * 70)
print("CTR PROJECT - RESULTS INTEGRATION")
print("=" * 70)

rows = []

for size, label in zip(SIZES, LABELS):
    experiment = read_json(
        RESULTS / f"experiment_{size}.json"
    )

    assert experiment["training_records"] == size
    assert experiment["test_records"] == 500000
    assert experiment["hash_dimensions"] == 262144
    assert experiment["max_iterations"] == 15
    assert experiment["reg_param"] == 0.01

    experiment["size_label"] = label

    experiment["persistence_policy"] = (
        "DISK_ONLY" if size == 20000000
        else "MEMORY_AND_DISK"
    )

    resource_path = RESULTS / f"resources_{size}.json"

    if resource_path.exists():
        resource = read_json(resource_path)

        assert resource["training_records"] == size
        assert resource["return_code"] == 0

        experiment["wall_clock_seconds"] = (
            resource["wall_clock_seconds"]
        )

        experiment["peak_rss_gib"] = (
            resource["peak_process_tree_rss_gib"]
        )

        experiment["memory_samples"] = (
            resource["number_of_samples"]
        )
    else:
        experiment["wall_clock_seconds"] = np.nan
        experiment["peak_rss_gib"] = np.nan
        experiment["memory_samples"] = np.nan

    rows.append(experiment)

df = pd.DataFrame(rows)

assert df["test_ctr"].nunique() == 1

df.to_csv(
    RESULTS / "experiment_summary.csv",
    index=False
)

print("\nEXPERIMENT SUMMARY")

print(
    df[[
        "size_label",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "total_runtime_seconds",
        "peak_rss_gib"
    ]].to_string(index=False)
)

print("\nSAVED: results/experiment_summary.csv")

x = np.arange(len(df))

# -------------------------------------------------
# 2. Predictive performance plots
# -------------------------------------------------

def metric_plot(metric, title, ylabel, filename,
                baseline=None, baseline_label=None):

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    values = df[metric].to_numpy()

    ax.plot(
        x, values,
        color=BLUE,
        marker="o",
        linewidth=2.6,
        markersize=7,
        label="Logistic Regression"
    )

    ax.scatter(
        x[-1], values[-1],
        color=TEAL,
        s=100,
        zorder=5
    )

    for i, value in enumerate(values):
        ax.annotate(
            f"{value:.4f}",
            (i, value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    if baseline is not None:
        if np.isscalar(baseline):
            ax.axhline(
                baseline,
                color=GRAY,
                linestyle="--",
                linewidth=1.6,
                label=baseline_label
            )
        else:
            ax.plot(
                x, baseline,
                color=GRAY,
                linestyle="--",
                linewidth=1.6,
                label=baseline_label
            )

    ax.set_xticks(x, LABELS)
    ax.set_xlabel("Training Dataset Size")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.margins(y=0.20)
    ax.legend(loc="best")

    add_note(fig, NOTE)
    save_figure(fig, filename)

metric_plot(
    "roc_auc",
    "ROC-AUC Improves with Training Data Volume",
    "ROC-AUC",
    "01_roc_auc",
    baseline=0.5,
    baseline_label="Constant CTR baseline"
)

metric_plot(
    "pr_auc",
    "PR-AUC Improves with Training Data Volume",
    "PR-AUC",
    "02_pr_auc",
    baseline=float(df["test_ctr"].iloc[0]),
    baseline_label="Positive-class prevalence"
)

metric_plot(
    "log_loss",
    "Larger Training Sets Reduce Log Loss",
    "Log Loss (lower is better)",
    "03_log_loss",
    baseline=df["baseline_log_loss"].to_numpy(),
    baseline_label="Constant CTR baseline"
)

# -------------------------------------------------
# 3. Runtime breakdown
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

feature = df["feature_runtime_seconds"].to_numpy()
training = df["training_runtime_seconds"].to_numpy()
evaluation = df["evaluation_runtime_seconds"].to_numpy()
total = df["total_runtime_seconds"].to_numpy()

other = np.maximum(
    total - feature - training - evaluation,
    0
)

ax.bar(
    x, feature,
    color=BLUE,
    label="Feature preparation"
)

ax.bar(
    x, training,
    bottom=feature,
    color=NAVY,
    label="Model training"
)

ax.bar(
    x, evaluation,
    bottom=feature + training,
    color=TEAL,
    label="Evaluation"
)

ax.bar(
    x, other,
    bottom=feature + training + evaluation,
    color=GRAY,
    label="Other overhead"
)

for i, value in enumerate(total):
    ax.text(
        i, value + max(total) * 0.025,
        f"{value:.1f}s",
        ha="center",
        fontweight="bold"
    )

ax.set_xticks(x, LABELS)
ax.set_xlabel("Training Dataset Size")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("Computational Cost by Training Size", loc="left")
ax.set_ylim(0, max(total) * 1.17)
ax.legend(loc="upper left")

add_note(fig, NOTE)
save_figure(fig, "04_runtime_breakdown")

# -------------------------------------------------
# 4. Training throughput
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8.5, 4.8))

throughput = df[
    "training_throughput_records_per_second"
].to_numpy()

ax.bar(
    x, throughput,
    color=[BLUE] * 4 + [TEAL],
    width=0.62
)

for i, value in enumerate(throughput):
    ax.text(
        i, value + max(throughput) * 0.025,
        f"{value:,.0f}",
        ha="center",
        fontsize=10,
        fontweight="bold"
    )

ax.set_xticks(x, LABELS)
ax.set_xlabel("Training Dataset Size")
ax.set_ylabel("Records / Second")
ax.set_title("Effective Model Training Throughput", loc="left")
ax.yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.0f}")
)
ax.set_ylim(0, max(throughput) * 1.20)

add_note(
    fig,
    "Throughput = training records / model fit time. " + NOTE
)

save_figure(fig, "05_training_throughput")

# -------------------------------------------------
# 5. Peak memory
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8.5, 4.8))

memory_df = df.dropna(subset=["peak_rss_gib"])

mx = np.arange(len(memory_df))
memory = memory_df["peak_rss_gib"].to_numpy()

ax.bar(
    mx, memory,
    color=[BLUE] * (len(memory_df) - 1) + [TEAL],
    width=0.58
)

for i, value in enumerate(memory):
    ax.text(
        i, value + 0.12,
        f"{value:.3f}",
        ha="center",
        fontweight="bold"
    )

ax.set_xticks(mx, memory_df["size_label"])
ax.set_xlabel("Training Dataset Size")
ax.set_ylabel("Peak Process-tree RSS (GiB)")
ax.set_title("Observed Peak Memory Usage", loc="left")
ax.set_ylim(0, max(memory) * 1.25)

add_note(
    fig,
    "100K pilot was not monitored. " + NOTE
)

save_figure(fig, "06_peak_memory")

# -------------------------------------------------
# 6. Memory optimization comparison
# -------------------------------------------------

before = read_json(
    RESULTS / "resources_20000000_oom.json"
)

after = read_json(
    RESULTS / "resources_20000000.json"
)

assert before["return_code"] != 0
assert after["return_code"] == 0

before_rss = before["peak_process_tree_rss_gib"]
after_rss = after["peak_process_tree_rss_gib"]

reduction = (
    (before_rss - after_rss) / before_rss * 100
)

optimization = pd.DataFrame([
    {
        "configuration": "MEMORY_AND_DISK",
        "status": "OOM",
        "peak_rss_gib": before_rss,
        "wall_clock_seconds": before["wall_clock_seconds"],
        "exit_code": before["return_code"]
    },
    {
        "configuration": "DISK_ONLY",
        "status": "Completed",
        "peak_rss_gib": after_rss,
        "wall_clock_seconds": after["wall_clock_seconds"],
        "exit_code": after["return_code"]
    }
])

optimization.to_csv(
    RESULTS / "memory_optimization.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7.5, 4.8))

ax.bar(
    [0, 1],
    [before_rss, after_rss],
    color=[RED, TEAL],
    width=0.48
)

for i, value in enumerate([before_rss, after_rss]):
    ax.text(
        i, value + 0.15,
        f"{value:.3f} GiB",
        ha="center",
        fontsize=13,
        fontweight="bold"
    )

ax.set_xticks(
    [0, 1],
    [
        "MEMORY_AND_DISK\nFailed (OOM)",
        "DISK_ONLY\nCompleted"
    ]
)

ax.set_ylabel("Peak Process-tree RSS (GiB)")
ax.set_title("Resolving the 20M Memory Bottleneck", loc="left")
ax.set_ylim(0, max(before_rss, after_rss) * 1.35)

ax.text(
    0.98, 0.96,
    f"{reduction:.1f}% lower observed peak RSS",
    transform=ax.transAxes,
    ha="right",
    va="top",
    color=TEAL,
    fontweight="bold"
)

add_note(
    fig,
    "Observed peaks from a failed run and a completed run; "
    "not identical completed workloads."
)

save_figure(fig, "07_memory_optimization")

# -------------------------------------------------
# 7. Memory usage over time
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 4.8))

for resource, label, color in [
    (before, "MEMORY_AND_DISK (OOM)", RED),
    (after, "DISK_ONLY (completed)", TEAL)
]:
    samples = pd.DataFrame(resource["samples"])

    ax.plot(
        samples["elapsed_seconds"],
        samples["rss_bytes"] / 1024**3,
        color=color,
        linewidth=1.4,
        label=label
    )

ax.set_xlabel("Elapsed Time (seconds)")
ax.set_ylabel("Process-tree RSS (GiB)")
ax.set_title("20M Experiment Memory Profile", loc="left")
ax.legend(loc="best")

add_note(
    fig,
    "RSS sampled approximately every 0.5 seconds."
)

save_figure(fig, "08_memory_profile")

# -------------------------------------------------
# 8. Performance-cost trade-off
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8.5, 4.8))

runtime = df["total_runtime_seconds"].to_numpy()
auc = df["roc_auc"].to_numpy()

ax.plot(
    runtime, auc,
    color=BLUE,
    linewidth=2,
    marker="o",
    markersize=7
)

ax.scatter(
    runtime[-1], auc[-1],
    color=TEAL,
    s=100,
    zorder=5
)

for label, rt, score in zip(LABELS, runtime, auc):
    ax.annotate(
        label,
        (rt, score),
        xytext=(8, -13),
        textcoords="offset points",
        fontweight="bold"
    )

ax.set_xscale("log")
ax.set_xlabel("Total Experiment Runtime (seconds, log scale)")
ax.set_ylabel("ROC-AUC")
ax.set_title("Predictive Performance vs. Computational Cost", loc="left")
ax.margins(x=0.15, y=0.15)

add_note(fig, NOTE)
save_figure(fig, "09_performance_cost_tradeoff")

# -------------------------------------------------
# 9. Final verification
# -------------------------------------------------

print("\n" + "=" * 70)
print("RESULTS INTEGRATION SUMMARY")
print("=" * 70)

print(f"Successful Experiments: {len(df)}")
print(f"Maximum Training Size: {max(SIZES):,}")
print(f"Fixed Test Size: {df['test_records'].iloc[0]:,}")
print(f"Best ROC-AUC: {df['roc_auc'].max():.6f}")
print(f"Best PR-AUC: {df['pr_auc'].max():.6f}")
print(f"Best Log Loss: {df['log_loss'].min():.6f}")
print(f"Observed Peak RSS Reduction: {reduction:.2f}%")
print(f"PNG Figures: {len(list(FIGURES.glob('*.png')))}")
print(f"PDF Figures: {len(list(FIGURES.glob('*.pdf')))}")
print("STATUS: RESULTS INTEGRATION COMPLETED")
print("=" * 70)
