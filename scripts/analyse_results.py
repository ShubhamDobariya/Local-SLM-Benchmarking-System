import json
import sys
import os
import glob

import pandas as pd

RESULTS_DIR = "results"


def load_latest() -> tuple:
    """Load the most recently saved benchmark JSON."""
    files = sorted(glob.glob(f"{RESULTS_DIR}/benchmark_*.json"), reverse=True)
    if not files:
        print("No result files found. Run benchmark.py first.")
        sys.exit(1)
    path = files[0]
    print(f"Loading: {path}\n")
    with open(path) as f:
        data = json.load(f)
    return data, path


def analyse(data: dict):
    runs_df = pd.DataFrame(data["runs"])

    # Filter out warmup and failed runs
    df = runs_df[(runs_df["is_warmup"] == False) & (runs_df["success"] == True)].copy()

    print("── Overall stats per model ──────────────────────────────")
    summary = (
        df.groupby("model")
        .agg(
            runs=("generation_s", "count"),
            avg_latency_s=("generation_s", "mean"),
            median_lat_s=("generation_s", "median"),
            avg_tps=("tokens_per_second", "mean"),
            avg_tokens_out=("tokens_out", "mean"),
            avg_mem_mb=("mem_delta_mb", "mean"),
        )
        .round(2)
    )
    print(summary.to_string())

    print("\n── Latency per model per category ───────────────────────")
    cat_pivot = df.pivot_table(
        values="generation_s",
        index="prompt_category",
        columns="model",
        aggfunc="mean",
    ).round(2)
    print(cat_pivot.to_string())

    print("\n── Tokens/sec per model per category ────────────────────")
    tps_pivot = df.pivot_table(
        values="tokens_per_second",
        index="prompt_category",
        columns="model",
        aggfunc="mean",
    ).round(2)
    print(tps_pivot.to_string())

    print("\n── Memory delta (MB) per model ──────────────────────────")
    mem = df.groupby("model")["mem_delta_mb"].agg(["mean", "max"]).round(2)
    print(mem.to_string())


if __name__ == "__main__":
    data, path = load_latest()
    analyse(data)
