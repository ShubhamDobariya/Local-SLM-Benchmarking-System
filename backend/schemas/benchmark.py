from pydantic import BaseModel, Field
from typing import List, Optional


class BenchmarkRequest(BaseModel):
    models: Optional[List[str]] = Field(
        default=None,
        description="Models to benchmark. If empty, runs all configured models.",
    )
    prompts: Optional[List[str]] = Field(
        default=None,
        description="Custom prompts. If empty, uses prompts from benchmark_config.yaml.",
    )
    repeat_count: int = Field(
        default=3,
        ge=1,
        le=10,
        description="How many times to repeat each prompt per model.",
    )


class SingleBenchmarkResult(BaseModel):
    model: str
    prompt_id: str
    prompt_text: str
    response: str
    latency_seconds: float
    tokens_generated: int
    tokens_per_second: float
    memory_used_mb: float
    success: bool
    error: Optional[str] = None


class BenchmarkSummary(BaseModel):
    model: str
    avg_latency_seconds: float
    avg_tokens_per_second: float
    avg_memory_mb: float
    success_rate: float
    total_runs: int


class BenchmarkResponse(BaseModel):
    status: str
    total_runs: int
    results: List[SingleBenchmarkResult]
    summary: List[BenchmarkSummary]
    output_file: str
