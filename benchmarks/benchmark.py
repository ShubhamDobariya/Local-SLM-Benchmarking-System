import asyncio
import csv
import json
import os
import sys
import time
import logging
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional

import httpx
import psutil
import yaml
from tqdm import tqdm

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.prompts import PROMPT_BANK, Prompt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Configuration
OLLAMA_URL = "http://localhost:11434"
RESULTS_DIR = "results"

MODELS = [
    "phi3:mini",
    "mistral:7b-instruct-q4_0",
    "llama3:8b-instruct-q4_0",
]

OLLAMA_OPTIONS = {
    "temperature": 0.1,  # low temp → reproducible outputs
    "num_predict": 300,  # cap tokens so tests don't run forever
    "num_ctx": 2048,
    "num_thread": 6,
    "num_batch": 128,
    "num_gpu": 0,
}

REPEAT_COUNT = 3  # runs per prompt per model
WARMUP_RUNS = 1  # throwaway run before measuring


# Data structures
@dataclass
class SingleRun:
    """One prompt × one model × one repeat."""

    model: str
    prompt_id: str
    prompt_category: str
    prompt_text: str
    run_number: int
    is_warmup: bool

    # Timing (from Ollama's internal nanosecond counters)
    total_duration_s: float = 0.0
    load_duration_s: float = 0.0
    prompt_eval_s: float = 0.0
    generation_s: float = 0.0  # total - load (fair latency)
    wall_time_s: float = 0.0  # actual elapsed wall clock

    # Throughput
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_per_second: float = 0.0

    # Memory (process RSS delta during the call)
    mem_before_mb: float = 0.0
    mem_after_mb: float = 0.0
    mem_delta_mb: float = 0.0

    # System memory snapshot
    system_ram_used_gb: float = 0.0
    system_ram_total_gb: float = 0.0
    swap_used_gb: float = 0.0

    # Output
    response: str = ""
    success: bool = False
    error: Optional[str] = None


@dataclass
class ModelSummary:
    """Aggregated stats for one model across all prompts."""

    model: str
    total_successful_runs: int
    total_failed_runs: int
    success_rate_pct: float

    avg_latency_s: float
    median_latency_s: float
    min_latency_s: float
    max_latency_s: float
    std_latency_s: float

    avg_tokens_per_second: float
    median_tokens_per_second: float

    avg_tokens_out: float
    avg_mem_delta_mb: float
    avg_system_ram_used_gb: float

    per_category: dict = field(default_factory=dict)


# Memory helpers
def get_process_mem_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1_048_576


def get_system_snapshot() -> dict:
    ram = psutil.virtual_memory()
    swap = psutil.swap_memory()
    return {
        "ram_used_gb": round(ram.used / 1_073_741_824, 2),
        "ram_total_gb": round(ram.total / 1_073_741_824, 2),
        "swap_used_gb": round(swap.used / 1_073_741_824, 2),
    }


# Ollama call
async def call_ollama(
    model: str,
    prompt: str,
    timeout: int = 180,
) -> dict:
    """
    Raw async call to Ollama. Returns the full response dict
    including all timing fields, or an error dict.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": OLLAMA_OPTIONS,
    }
    t_start = time.time()
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=10.0, read=float(timeout), write=10.0, pool=5.0
            )
        ) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            data["_wall_time_s"] = time.time() - t_start
            return data
    except httpx.TimeoutException:
        return {"error": "timeout", "_wall_time_s": time.time() - t_start}
    except httpx.ConnectError:
        return {"error": "connection_refused", "_wall_time_s": 0.0}
    except Exception as e:
        return {"error": str(e), "_wall_time_s": time.time() - t_start}


# Parse Ollama response into a SingleRun
def parse_run(
    data: dict,
    model: str,
    prompt: Prompt,
    run_number: int,
    is_warmup: bool,
    mem_before: float,
    mem_after: float,
    sys_snap: dict,
) -> SingleRun:

    run = SingleRun(
        model=model,
        prompt_id=prompt.id,
        prompt_category=prompt.category,
        prompt_text=prompt.text,
        run_number=run_number,
        is_warmup=is_warmup,
        mem_before_mb=round(mem_before, 2),
        mem_after_mb=round(mem_after, 2),
        mem_delta_mb=round(mem_after - mem_before, 2),
        system_ram_used_gb=sys_snap["ram_used_gb"],
        system_ram_total_gb=sys_snap["ram_total_gb"],
        swap_used_gb=sys_snap["swap_used_gb"],
        wall_time_s=round(data.get("_wall_time_s", 0.0), 3),
    )

    if "error" in data:
        run.error = data["error"]
        run.success = False
        return run

    # All Ollama durations are in nanoseconds
    ns = 1_000_000_000
    total_ns = data.get("total_duration", 0)
    load_ns = data.get("load_duration", 0)
    peval_ns = data.get("prompt_eval_duration", 0)
    eval_ns = data.get("eval_duration", 1)

    tokens_in = data.get("prompt_eval_count", 0)
    tokens_out = data.get("eval_count", 0)
    tps = tokens_out / (eval_ns / ns) if eval_ns > 0 else 0.0

    run.total_duration_s = round(total_ns / ns, 3)
    run.load_duration_s = round(load_ns / ns, 3)
    run.prompt_eval_s = round(peval_ns / ns, 3)
    # generation_s excludes model loading — this is the FAIR latency
    run.generation_s = round((total_ns - load_ns) / ns, 3)
    run.tokens_in = tokens_in
    run.tokens_out = tokens_out
    run.tokens_per_second = round(tps, 2)
    run.response = data.get("response", "").strip()
    run.success = True
    return run


# Warmup
async def warmup_model(model: str) -> bool:
    """
    Send a trivial prompt to force Ollama to load the model.
    Returns True if successful. Waits up to 120s.
    """
    logger.info(f"  Warming up {model}...")
    t0 = time.time()
    out = await call_ollama(model, "Hi", timeout=120)
    elapsed = time.time() - t0
    ok = "error" not in out
    status = "OK" if ok else f"FAILED ({out.get('error')})"
    logger.info(f"  Warmup {status} in {elapsed:.1f}s")
    return ok


# Per-model benchmark
async def benchmark_model(
    model: str,
    prompts: List[Prompt],
) -> List[SingleRun]:
    """
    Runs all prompts × REPEAT_COUNT for a single model.
    Warmup run comes first and is stored but flagged is_warmup=True.
    """
    all_runs: List[SingleRun] = []

    # 1 ── Warmup pass (pre-heats CPU cache, loads model)
    ok = await warmup_model(model)
    if not ok:
        logger.error(f"  Cannot warm up {model} — skipping.")
        return []

    total_runs = len(prompts) * REPEAT_COUNT
    pbar = tqdm(
        total=total_runs,
        desc=f"  {model[:28]:28s}",
        unit="run",
        ncols=80,
    )

    # 2 ── Measurement runs
    for prompt in prompts:
        for rep in range(REPEAT_COUNT):
            mem_before = get_process_mem_mb()
            data = await call_ollama(model, prompt.text)
            mem_after = get_process_mem_mb()
            sys_snap = get_system_snapshot()

            run = parse_run(
                data,
                model,
                prompt,
                run_number=rep + 1,
                is_warmup=False,
                mem_before=mem_before,
                mem_after=mem_after,
                sys_snap=sys_snap,
            )
            all_runs.append(run)
            pbar.update(1)

            if not run.success:
                logger.warning(
                    f"  Run failed: model={model} "
                    f"prompt={prompt.id} error={run.error}"
                )

            # Small pause between runs — lets the CPU cool and
            # avoids Ollama's internal queue backing up
            await asyncio.sleep(0.5)

    pbar.close()
    return all_runs


# Summary computation
def compute_summary(model: str, runs: List[SingleRun]) -> ModelSummary:
    successful = [r for r in runs if r.success and not r.is_warmup]
    failed = [r for r in runs if not r.success and not r.is_warmup]

    latencies = [r.generation_s for r in successful]
    tps_vals = [r.tokens_per_second for r in successful]
    mem_vals = [r.mem_delta_mb for r in successful]
    ram_vals = [r.system_ram_used_gb for r in successful]
    tok_vals = [r.tokens_out for r in successful]

    def safe_stat(fn, lst, default=0.0):
        return round(fn(lst), 3) if lst else default

    # Per-category breakdown
    categories = set(r.prompt_category for r in successful)
    per_cat = {}
    for cat in categories:
        cat_runs = [r for r in successful if r.prompt_category == cat]
        per_cat[cat] = {
            "avg_latency_s": round(
                statistics.mean([r.generation_s for r in cat_runs]), 3
            ),
            "avg_tps": round(
                statistics.mean([r.tokens_per_second for r in cat_runs]), 2
            ),
            "run_count": len(cat_runs),
        }

    return ModelSummary(
        model=model,
        total_successful_runs=len(successful),
        total_failed_runs=len(failed),
        success_rate_pct=round(len(successful) / max(len(runs), 1) * 100, 1),
        avg_latency_s=safe_stat(statistics.mean, latencies),
        median_latency_s=safe_stat(statistics.median, latencies),
        min_latency_s=safe_stat(min, latencies),
        max_latency_s=safe_stat(max, latencies),
        std_latency_s=(
            safe_stat(statistics.stdev, latencies) if len(latencies) > 1 else 0.0
        ),
        avg_tokens_per_second=safe_stat(statistics.mean, tps_vals),
        median_tokens_per_second=safe_stat(statistics.median, tps_vals),
        avg_tokens_out=safe_stat(statistics.mean, tok_vals),
        avg_mem_delta_mb=safe_stat(statistics.mean, mem_vals),
        avg_system_ram_used_gb=safe_stat(statistics.mean, ram_vals),
        per_category=per_cat,
    )


# Save results
def save_results(
    all_runs: List[SingleRun],
    summaries: List[ModelSummary],
    timestamp: str,
) -> tuple[str, str]:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # JSON (full detail)
    json_path = f"{RESULTS_DIR}/benchmark_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {
                    "timestamp": timestamp,
                    "models": MODELS,
                    "repeat_count": REPEAT_COUNT,
                    "ollama_url": OLLAMA_URL,
                    "options": OLLAMA_OPTIONS,
                },
                "summaries": [asdict(s) for s in summaries],
                "runs": [asdict(r) for r in all_runs],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # CSV (flat — easy to open in Excel / pandas)
    csv_path = f"{RESULTS_DIR}/benchmark_{timestamp}.csv"
    if all_runs:
        fieldnames = list(asdict(all_runs[0]).keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for run in all_runs:
                writer.writerow(asdict(run))

    logger.info(f"Results saved:\n  JSON → {json_path}\n  CSV  → {csv_path}")
    return json_path, csv_path


# Print summary table
def print_summary_table(summaries: List[ModelSummary]):
    print(f"\n{'═' * 72}")
    print(f"  BENCHMARK RESULTS SUMMARY")
    print(f"{'═' * 72}")
    print(
        f"  {'Model':<32} {'Avg lat':>8} {'Median':>8} "
        f"{'Avg TPS':>8} {'SuccRate':>9}"
    )
    print(f"  {'─' * 68}")
    for s in summaries:
        print(
            f"  {s.model:<32} "
            f"{s.avg_latency_s:>7.2f}s "
            f"{s.median_latency_s:>7.2f}s "
            f"{s.avg_tokens_per_second:>8.1f} "
            f"{s.success_rate_pct:>8.0f}%"
        )
    print(f"{'═' * 72}\n")

    print("  Per-category breakdown:")
    print(f"  {'─' * 68}")
    for s in summaries:
        print(f"\n  {s.model}")
        for cat, stats in s.per_category.items():
            print(
                f"    {cat:<18} "
                f"avg_lat={stats['avg_latency_s']:.2f}s  "
                f"avg_tps={stats['avg_tps']:.1f}"
            )


# Main entry point
async def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{'═' * 72}")
    print(f"  LOCAL SLM BENCHMARK  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Models : {len(MODELS)}")
    print(
        f"  Prompts: {len(PROMPT_BANK)} × {REPEAT_COUNT} repeats "
        f"= {len(PROMPT_BANK) * REPEAT_COUNT} runs per model"
    )
    print(f"  Total  : ~{len(MODELS) * len(PROMPT_BANK) * REPEAT_COUNT} runs")
    print(f"{'═' * 72}\n")

    # Preflight: check Ollama is running
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as c:
            r = await c.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
        logger.info("Ollama is reachable.")
    except Exception:
        print("ERROR: Cannot reach Ollama. Run: ollama serve")
        sys.exit(1)

    # Check for swap pressure before starting
    snap = get_system_snapshot()
    print(
        f"  System RAM : {snap['ram_used_gb']:.1f} / "
        f"{snap['ram_total_gb']:.1f} GB used"
    )
    print(f"  Swap in use: {snap['swap_used_gb']:.2f} GB")
    if snap["swap_used_gb"] > 0.5:
        print(
            "  WARNING: Swap usage is high. Close other apps "
            "for reliable benchmarks.\n"
        )

    # Run benchmark for each model (one at a time to avoid RAM pressure)
    all_runs: List[SingleRun] = []
    summaries: List[ModelSummary] = []

    for model in MODELS:
        print(f"\nBenchmarking: {model}")
        print(f"{'─' * 50}")
        runs = await benchmark_model(model, PROMPT_BANK)
        all_runs.extend(runs)

        if runs:
            summary = compute_summary(model, runs)
            summaries.append(summary)
        else:
            logger.warning(f"No results for {model} — skipping summary.")

    # Save everything
    json_path, csv_path = save_results(all_runs, summaries, timestamp)

    # Print human-readable table
    print_summary_table(summaries)

    print(f"  Files saved:")
    print(f"    {json_path}")
    print(f"    {csv_path}")
    print(
        f"\n  Next step: run  python benchmarks/visualizer.py  "
        f"to generate charts.\n"
    )


if __name__ == "__main__":
    asyncio.run(main())
