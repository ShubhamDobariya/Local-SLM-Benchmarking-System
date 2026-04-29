import time
import json
import os
import psutil
import logging
from typing import List
from datetime import datetime

import yaml

from backend.config import settings, get_available_models
from backend.schemas.chat import ChatRequest
from backend.schemas.benchmark import (
    BenchmarkRequest,
    BenchmarkResponse,
    SingleBenchmarkResult,
    BenchmarkSummary,
)
from backend.services.ollama_client import ollama_client

logger = logging.getLogger(__name__)
RESULTS_DIR = "results"


class BenchmarkService:

    def _load_prompts(self) -> List[dict]:
        """Load prompts from benchmark_config.yaml."""
        try:
            with open("configs/benchmark_config.yaml", "r") as f:
                config = yaml.safe_load(f)
                return config.get("benchmark", {}).get("prompts", [])
        except FileNotFoundError:
            # Fallback prompts if config file missing
            return [
                {"id": "default_1", "text": "Explain what machine learning is."},
                {"id": "default_2", "text": "Write a Python hello world function."},
            ]

    def _get_memory_usage_mb(self) -> float:
        """Returns current process memory usage in MB."""
        process = psutil.Process(os.getpid())
        return round(process.memory_info().rss / 1_048_576, 2)

    def _compute_summary(
        self, results: List[SingleBenchmarkResult]
    ) -> List[BenchmarkSummary]:
        """Aggregates per-run results into per-model summary stats."""
        from collections import defaultdict

        grouped = defaultdict(list)
        for r in results:
            grouped[r.model].append(r)

        summaries = []
        for model, runs in grouped.items():
            successful = [r for r in runs if r.success]
            summaries.append(
                BenchmarkSummary(
                    model=model,
                    avg_latency_seconds=(
                        round(
                            sum(r.latency_seconds for r in successful)
                            / len(successful),
                            3,
                        )
                        if successful
                        else 0.0
                    ),
                    avg_tokens_per_second=(
                        round(
                            sum(r.tokens_per_second for r in successful)
                            / len(successful),
                            2,
                        )
                        if successful
                        else 0.0
                    ),
                    avg_memory_mb=(
                        round(
                            sum(r.memory_used_mb for r in successful) / len(successful),
                            2,
                        )
                        if successful
                        else 0.0
                    ),
                    success_rate=round(len(successful) / len(runs), 2),
                    total_runs=len(runs),
                )
            )
        return summaries

    def _save_results(self, results: List[SingleBenchmarkResult]) -> str:
        """Saves results to a timestamped JSON file."""
        os.makedirs(RESULTS_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = f"{RESULTS_DIR}/benchmark_{timestamp}.json"
        with open(filepath, "w") as f:
            json.dump([r.model_dump() for r in results], f, indent=2)
        logger.info(f"Results saved to {filepath}")
        return filepath

    async def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        models = request.models or get_available_models()
        prompts = self._load_prompts()
        repeat = request.repeat_count or settings.benchmark_repeat
        all_results: List[SingleBenchmarkResult] = []

        for model in models:
            logger.info(f"Benchmarking model: {model}")
            for prompt in prompts:
                for run_num in range(repeat):
                    logger.info(
                        f"  [{model}] prompt={prompt['id']} "
                        f"run={run_num + 1}/{repeat}"
                    )
                    mem_before = self._get_memory_usage_mb()

                    chat_request = ChatRequest(
                        model=model,
                        prompt=prompt["text"],
                        temperature=0.1,  # low temp for reproducible benchmarks
                        max_tokens=256,
                        stream=False,
                    )
                    response = await ollama_client.generate(chat_request)
                    mem_after = self._get_memory_usage_mb()

                    all_results.append(
                        SingleBenchmarkResult(
                            model=model,
                            prompt_id=prompt["id"],
                            prompt_text=prompt["text"],
                            response=response.response,
                            latency_seconds=response.response_time_seconds,
                            tokens_generated=response.tokens_generated,
                            tokens_per_second=response.tokens_per_second,
                            memory_used_mb=mem_after - mem_before,
                            success=response.success,
                            error=response.error,
                        )
                    )

        output_file = self._save_results(all_results)
        summary = self._compute_summary(all_results)

        return BenchmarkResponse(
            status="completed",
            total_runs=len(all_results),
            results=all_results,
            summary=summary,
            output_file=output_file,
        )

    def list_result_files(self) -> dict:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        files = sorted(
            [f for f in os.listdir(RESULTS_DIR) if f.endswith(".json")], reverse=True
        )
        return {"result_files": files, "count": len(files)}
