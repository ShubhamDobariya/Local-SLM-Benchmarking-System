"""
Generates 8 publication-quality charts from benchmark and evaluation results.
All charts saved to results/charts/ as high-resolution PNG files.

Usage:
    python benchmarks/visualizer.py
    python benchmarks/visualizer.py --benchmark results/benchmark_XYZ.json
    python benchmarks/visualizer.py --no-quality   # skip quality charts
"""

import argparse
import glob
import json
import os
import sys
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — works without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

# Style constants
CHARTS_DIR = "results/charts"

# Short display names so axis labels don't overflow
MODEL_LABELS = {
    "phi3:mini": "Phi-3 Mini",
    "mistral:7b-instruct-q4_0": "Mistral 7B Q4",
    "llama3:8b-instruct-q4_0": "LLaMA 3 8B Q4",
}

# Consistent colour palette across all charts
MODEL_COLOURS = {
    "Phi-3 Mini": "#4E9AF1",  # blue
    "Mistral 7B Q4": "#F5A623",  # amber
    "LLaMA 3 8B Q4": "#7ED321",  # green
}

CATEGORY_ORDER = ["factual", "instruction", "reasoning", "coding", "summarisation"]

# Global matplotlib theme
plt.rcParams.update(
    {
        "figure.facecolor": "#0D1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#C9D1D9",
        "axes.titlecolor": "#E6EDF3",
        "xtick.color": "#8B949E",
        "ytick.color": "#8B949E",
        "text.color": "#C9D1D9",
        "grid.color": "#21262D",
        "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.facecolor": "#161B22",
        "legend.edgecolor": "#30363D",
        "figure.dpi": 150,
    }
)


# Data loading


def load_benchmark(path: Optional[str] = None) -> dict:
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    files = sorted(
        [f for f in glob.glob("results/benchmark_*.json") if "_quality" not in f],
        reverse=True,
    )
    if not files:
        print("No benchmark results found. Run benchmark.py first.")
        sys.exit(1)
    print(f"  Loading benchmark : {files[0]}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def load_quality(benchmark_path: Optional[str] = None) -> Optional[dict]:
    if benchmark_path:
        quality_path = benchmark_path.replace(".json", "_quality.json")
    else:
        files = sorted(glob.glob("results/benchmark_*_quality.json"), reverse=True)
        if not files:
            return None
        quality_path = files[0]
    if not os.path.exists(quality_path):
        return None
    print(f"  Loading quality   : {quality_path}")
    with open(quality_path, encoding="utf-8") as f:
        return json.load(f)


def build_runs_df(data: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["runs"])
    df = df[(df["is_warmup"] == False) & (df["success"] == True)].copy()
    df["model_label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    return df


def build_quality_df(qdata: dict) -> pd.DataFrame:
    df = pd.DataFrame(qdata["scores"])
    df["model_label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    return df


# Helpers


def save(fig: plt.Figure, filename: str):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    path = os.path.join(CHARTS_DIR, filename)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def model_color_list(labels):
    return [MODEL_COLOURS.get(l, "#888888") for l in labels]


# CHART 1 — Average Latency Comparison (Horizontal Bar)


def chart_latency_bar(df: pd.DataFrame):
    summary = (
        df.groupby("model_label")["generation_s"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("mean")
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = summary["model_label"].tolist()
    means = summary["mean"].tolist()
    stds = summary["std"].tolist()
    colors = model_color_list(labels)
    y_pos = range(len(labels))

    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=colors,
        edgecolor="none",
        error_kw={"ecolor": "#8B949E", "capsize": 5, "linewidth": 1.2},
        height=0.55,
    )

    # Value labels inside bars
    for bar, val, std in zip(bars, means, stds):
        ax.text(
            val - 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}s ± {std:.1f}s",
            va="center",
            ha="right",
            color="white",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Average Generation Latency (seconds)", fontsize=11)
    ax.set_title("Model Latency Comparison\n(lower is better)", pad=12)
    ax.xaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotation
    fastest = summary.iloc[0]["model_label"]
    ax.text(
        0.98,
        0.04,
        f"Fastest: {fastest}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#8B949E",
        fontsize=9,
        style="italic",
    )

    fig.tight_layout()
    save(fig, "01_latency_bar.png")


# CHART 2 — Tokens Per Second (Bar + individual points)


def chart_tps_bar(df: pd.DataFrame):
    summary = (
        df.groupby("model_label")["tokens_per_second"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = summary["model_label"].tolist()
    means = summary["mean"].tolist()
    stds = summary["std"].tolist()
    colors = model_color_list(labels)
    x_pos = np.arange(len(labels))

    ax.bar(
        x_pos,
        means,
        yerr=stds,
        color=colors,
        edgecolor="none",
        error_kw={"ecolor": "#8B949E", "capsize": 6, "linewidth": 1.2},
        width=0.5,
        zorder=2,
    )

    # Overlay individual run scatter
    for i, label in enumerate(labels):
        pts = df[df["model_label"] == label]["tokens_per_second"].values
        jitter = np.random.uniform(-0.15, 0.15, len(pts))
        ax.scatter(
            i + jitter,
            pts,
            color="white",
            s=18,
            alpha=0.5,
            zorder=3,
        )

    # Value labels
    for i, (val, std) in enumerate(zip(means, stds)):
        ax.text(
            i,
            val + std + 0.15,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Tokens per Second (tok/s)", fontsize=11)
    ax.set_title("Inference Throughput Comparison\n(higher is better)", pad=12)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # White dots = legend
    ax.scatter([], [], color="white", s=18, alpha=0.5, label="Individual runs")
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    save(fig, "02_tokens_per_second.png")


# CHART 3 — Latency Heatmap by Model × Category


def chart_latency_heatmap(df: pd.DataFrame):
    pivot = df.pivot_table(
        values="generation_s",
        index="model_label",
        columns="prompt_category",
        aggfunc="mean",
    )
    # Reorder columns
    cols = [c for c in CATEGORY_ORDER if c in pivot.columns]
    pivot = pivot[cols]

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(
        pivot,
        ax=ax,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="#0D1117",
        cbar_kws={"label": "Avg Latency (s)", "shrink": 0.8},
        annot_kws={"size": 11, "weight": "bold"},
    )

    ax.set_title("Average Latency (seconds) by Model × Task Category", pad=14)
    ax.set_xlabel("Task Category", fontsize=11)
    ax.set_ylabel("")
    ax.set_xticklabels(
        [c.capitalize() for c in pivot.columns],
        rotation=0,
        fontsize=10,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)

    fig.tight_layout()
    save(fig, "03_latency_heatmap.png")


# CHART 4 — Latency Distribution (Box + Strip)


def chart_latency_boxplot(df: pd.DataFrame):
    order = (
        df.groupby("model_label")["generation_s"].mean().sort_values().index.tolist()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    # Box plot
    bp = ax.boxplot(
        [df[df["model_label"] == m]["generation_s"].values for m in order],
        vert=True,
        patch_artist=True,
        notch=False,
        medianprops={"color": "white", "linewidth": 2},
        whiskerprops={"color": "#8B949E"},
        capprops={"color": "#8B949E"},
        flierprops={
            "marker": "o",
            "markersize": 4,
            "markerfacecolor": "#8B949E",
            "alpha": 0.5,
        },
        widths=0.45,
    )

    for patch, label in zip(bp["boxes"], order):
        patch.set_facecolor(MODEL_COLOURS.get(label, "#888"))
        patch.set_alpha(0.75)
        patch.set_edgecolor("none")

    # Strip overlay
    for i, label in enumerate(order, start=1):
        pts = df[df["model_label"] == label]["generation_s"].values
        jitter = np.random.uniform(-0.12, 0.12, len(pts))
        ax.scatter(
            i + jitter,
            pts,
            color=MODEL_COLOURS.get(label, "#888"),
            s=22,
            alpha=0.7,
            zorder=5,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, fontsize=11)
    ax.set_ylabel("Generation Latency (seconds)", fontsize=11)
    ax.set_title(
        "Latency Distribution Across All Prompts & Repeats\n"
        "(box = IQR, line = median, dots = individual runs)",
        pad=12,
    )
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save(fig, "04_latency_boxplot.png")


# CHART 5 — Quality Radar / Spider Chart


def chart_quality_radar(qdf: pd.DataFrame):
    categories = [
        "keyword_score",
        "rouge1_f",
        "rougeL_f",
        "judge_accuracy",
        "judge_coherence",
        "judge_completeness",
    ]
    cat_labels = [
        "Keyword\nMatch",
        "ROUGE-1",
        "ROUGE-L",
        "Judge\nAccuracy",
        "Judge\nCoherence",
        "Judge\nComplete",
    ]

    # Normalise all scores to 0–1 for radar display
    qdf = qdf.copy()
    for col in ["judge_accuracy", "judge_coherence", "judge_completeness"]:
        qdf[col] = qdf[col] / 5.0

    models = qdf["model_label"].unique()
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
    ax.set_facecolor("#161B22")
    ax.spines["polar"].set_color("#30363D")

    for model in models:
        row = qdf[qdf["model_label"] == model][categories].mean()
        values = row.tolist() + row.tolist()[:1]
        color = MODEL_COLOURS.get(model, "#888")
        ax.plot(angles, values, color=color, linewidth=2.2, label=model)
        ax.fill(angles, values, color=color, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cat_labels, size=10, color="#C9D1D9")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], size=8, color="#8B949E")
    ax.yaxis.grid(True, color="#21262D", linewidth=0.8)
    ax.xaxis.grid(True, color="#21262D", linewidth=0.8)

    ax.set_title(
        "Response Quality Radar\n(all metrics normalised 0–1)",
        pad=22,
        color="#E6EDF3",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=10, framealpha=0.8
    )

    fig.tight_layout()
    save(fig, "05_quality_radar.png")


# CHART 6 — Quality by Category (Grouped Bars)


def chart_quality_by_category(qdf: pd.DataFrame):
    pivot = qdf.pivot_table(
        values="combined_score",
        index="prompt_category",
        columns="model_label",
        aggfunc="mean",
    )
    cats = [c for c in CATEGORY_ORDER if c in pivot.index]
    pivot = pivot.loc[cats]

    models = [m for m in MODEL_COLOURS if m in pivot.columns]
    x = np.arange(len(cats))
    width = 0.25
    offsets = [-width, 0, width]

    fig, ax = plt.subplots(figsize=(11, 5.5))

    for i, model in enumerate(models):
        if model not in pivot.columns:
            continue
        vals = pivot[model].values
        bars = ax.bar(
            x + offsets[i],
            vals,
            width=width - 0.02,
            color=MODEL_COLOURS[model],
            edgecolor="none",
            label=model,
            zorder=2,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.08,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                color="white",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats], fontsize=11)
    ax.set_ylabel("Combined Quality Score (0–10)", fontsize=11)
    ax.set_title("Response Quality by Task Category\n(higher is better)", pad=12)
    ax.set_ylim(0, 11)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save(fig, "06_quality_by_category.png")


# CHART 7 ★ — Speed vs Quality Scatter (THE key figure)


def chart_speed_vs_quality(df: pd.DataFrame, qdf: pd.DataFrame):
    """
    X-axis: average tokens/sec  (speed)
    Y-axis: average combined quality score
    Bubble size: average latency (bigger = slower)
    This is the centrepiece figure of the report.
    """
    perf = (
        df.groupby("model_label")
        .agg(avg_tps=("tokens_per_second", "mean"), avg_lat=("generation_s", "mean"))
        .reset_index()
    )
    qual = (
        qdf.groupby("model_label")["combined_score"]
        .mean()
        .reset_index()
        .rename(columns={"combined_score": "avg_quality"})
    )
    merged = perf.merge(qual, on="model_label")

    fig, ax = plt.subplots(figsize=(9, 6.5))

    for _, row in merged.iterrows():
        label = row["model_label"]
        color = MODEL_COLOURS.get(label, "#888")
        # Bubble area proportional to latency
        size = (row["avg_lat"] / merged["avg_lat"].max()) * 2200 + 400

        ax.scatter(
            row["avg_tps"],
            row["avg_quality"],
            s=size,
            color=color,
            alpha=0.82,
            edgecolors="white",
            linewidths=1.5,
            zorder=5,
        )
        # Model label — offset to avoid overlapping the bubble
        offset_x = 0.15
        offset_y = 0.12 if row["avg_tps"] < merged["avg_tps"].mean() else -0.20
        ax.annotate(
            label,
            xy=(row["avg_tps"], row["avg_quality"]),
            xytext=(row["avg_tps"] + offset_x, row["avg_quality"] + offset_y),
            color="white",
            fontsize=11,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#8B949E", "lw": 0.8},
        )
        # Latency annotation inside bubble
        ax.text(
            row["avg_tps"],
            row["avg_quality"],
            f"{row['avg_lat']:.0f}s",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )

    # Ideal corner annotation
    ax.text(
        merged["avg_tps"].max() * 0.95,
        merged["avg_quality"].max() * 0.99,
        "← ideal: fast + high quality",
        ha="right",
        color="#8B949E",
        fontsize=9,
        style="italic",
    )

    # Quadrant dividers
    mid_x = merged["avg_tps"].mean()
    mid_y = merged["avg_quality"].mean()
    ax.axvline(mid_x, color="#30363D", linewidth=0.8, linestyle="--")
    ax.axhline(mid_y, color="#30363D", linewidth=0.8, linestyle="--")

    ax.set_xlabel("Average Tokens per Second  (speed →)", fontsize=11)
    ax.set_ylabel("Average Combined Quality Score (0–10)", fontsize=11)
    ax.set_title(
        "Speed vs Quality Trade-off\n"
        "(bubble size = avg latency — larger bubbles are slower)",
        pad=14,
    )
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend for bubble size
    for lat_s, label_s in [(15, "15s"), (30, "30s"), (45, "45s")]:
        sz = (lat_s / merged["avg_lat"].max()) * 2200 + 400
        ax.scatter(
            [],
            [],
            s=sz,
            color="#8B949E",
            alpha=0.5,
            edgecolors="white",
            linewidths=1,
            label=f"Latency ≈ {label_s}",
        )
    ax.legend(
        title="Bubble size",
        loc="lower right",
        fontsize=9,
        title_fontsize=9,
        framealpha=0.7,
    )

    fig.tight_layout()
    save(fig, "07_speed_vs_quality.png")


# CHART 8 — 4-Panel Dashboard Summary


def chart_dashboard(df: pd.DataFrame, qdf: pd.DataFrame):
    """
    Single figure with 4 panels — the one-slide summary for presentations.
      Top-left  : avg latency bar
      Top-right : tokens/sec bar
      Bot-left  : quality combined bar
      Bot-right : latency heatmap (categories)
    """
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        "Local SLM Benchmark Dashboard — Phi-3 Mini vs Mistral 7B Q4 vs LLaMA 3 8B Q4",
        fontsize=14,
        fontweight="bold",
        color="#E6EDF3",
        y=0.98,
    )

    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor("#161B22")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363D")

    order_lat = (
        df.groupby("model_label")["generation_s"].mean().sort_values().index.tolist()
    )

    # Panel 1: Latency
    lats = [df[df["model_label"] == m]["generation_s"].mean() for m in order_lat]
    stds = [df[df["model_label"] == m]["generation_s"].std() for m in order_lat]
    cols = model_color_list(order_lat)
    bars = ax1.barh(
        order_lat,
        lats,
        xerr=stds,
        color=cols,
        error_kw={"ecolor": "#8B949E", "capsize": 4},
        height=0.5,
        edgecolor="none",
    )
    for bar, val in zip(bars, lats):
        ax1.text(
            val - 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}s",
            va="center",
            ha="right",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    ax1.set_title("Avg Latency (lower = better)", fontsize=11)
    ax1.set_xlabel("seconds")
    ax1.xaxis.grid(True, alpha=0.3)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Tokens/sec
    order_tps = (
        df.groupby("model_label")["tokens_per_second"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    tps_vals = [
        df[df["model_label"] == m]["tokens_per_second"].mean() for m in order_tps
    ]
    cols2 = model_color_list(order_tps)
    xp = np.arange(len(order_tps))
    ax2.bar(xp, tps_vals, color=cols2, edgecolor="none", width=0.5)
    for i, v in enumerate(tps_vals):
        ax2.text(
            i,
            v + 0.1,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(order_tps, fontsize=9)
    ax2.set_title("Throughput (higher = better)", fontsize=11)
    ax2.set_ylabel("tok/s")
    ax2.yaxis.grid(True, alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: Quality combined
    qual_summary = (
        qdf.groupby("model_label")["combined_score"].mean().sort_values(ascending=False)
    )
    cols3 = model_color_list(qual_summary.index.tolist())
    xp3 = np.arange(len(qual_summary))
    ax3.bar(xp3, qual_summary.values, color=cols3, edgecolor="none", width=0.5)
    for i, v in enumerate(qual_summary.values):
        ax3.text(
            i,
            v + 0.08,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    ax3.set_xticks(xp3)
    ax3.set_xticklabels(qual_summary.index.tolist(), fontsize=9)
    ax3.set_title("Combined Quality Score / 10 (higher = better)", fontsize=11)
    ax3.set_ylabel("score")
    ax3.set_ylim(0, 10.5)
    ax3.yaxis.grid(True, alpha=0.3)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Panel 4: Latency heatmap
    pivot = df.pivot_table(
        values="generation_s",
        index="model_label",
        columns="prompt_category",
        aggfunc="mean",
    )
    cols_ord = [c for c in CATEGORY_ORDER if c in pivot.columns]
    pivot = pivot[cols_ord]
    sns.heatmap(
        pivot,
        ax=ax4,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        linewidths=0.4,
        linecolor="#0D1117",
        cbar_kws={"shrink": 0.8, "label": "seconds"},
        annot_kws={"size": 9, "weight": "bold"},
    )
    ax4.set_title("Latency by Category (seconds)", fontsize=11)
    ax4.set_xlabel("")
    ax4.set_ylabel("")
    ax4.set_xticklabels(
        [c.capitalize() for c in cols_ord],
        rotation=20,
        ha="right",
        fontsize=9,
    )
    ax4.set_yticklabels(ax4.get_yticklabels(), rotation=0, fontsize=9)

    fig.savefig(
        os.path.join(CHARTS_DIR, "08_dashboard.png"),
        bbox_inches="tight",
        dpi=150,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    os.makedirs(CHARTS_DIR, exist_ok=True)
    print(f"  ✓ Saved: {CHARTS_DIR}/08_dashboard.png")


# MAIN


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark charts")
    parser.add_argument(
        "--benchmark", type=str, default=None, help="Path to benchmark JSON file"
    )
    parser.add_argument(
        "--no-quality",
        action="store_true",
        help="Skip quality charts (no evaluator output needed)",
    )
    args = parser.parse_args()

    print("\n── Loading data ─────────────────────────────────────────────")
    bench_data = load_benchmark(args.benchmark)
    quality_data = None if args.no_quality else load_quality(args.benchmark)

    df = build_runs_df(bench_data)
    qdf = build_quality_df(quality_data) if quality_data else None

    print(f"\n  Benchmark runs : {len(df)}")
    print(f"  Models         : {df['model_label'].unique().tolist()}")
    if qdf is not None:
        print(f"  Quality scores : {len(qdf)}")

    print("\n── Generating charts ────────────────────────────────────────")

    # Performance charts (always generated)
    chart_latency_bar(df)
    chart_tps_bar(df)
    chart_latency_heatmap(df)
    chart_latency_boxplot(df)

    # Quality charts (require evaluator output)
    if qdf is not None:
        chart_quality_radar(qdf)
        chart_quality_by_category(qdf)
        chart_speed_vs_quality(df, qdf)
        chart_dashboard(df, qdf)
    else:
        print(
            "\n  Quality charts skipped — no quality file found.\n"
            "  Run: python benchmarks/evaluator.py  first.\n"
            "  Or use --no-quality to suppress this message."
        )

    print(f"\n── Done ─────────────────────────────────────────────────────")
    print(f"  Charts saved to: {os.path.abspath(CHARTS_DIR)}/")
    print(f"  Open the folder to view all 8 PNG files.\n")


if __name__ == "__main__":
    main()
