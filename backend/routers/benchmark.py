from fastapi import APIRouter, BackgroundTasks, HTTPException
from backend.schemas.benchmark import BenchmarkRequest, BenchmarkResponse
from backend.services.benchmark_service import BenchmarkService

router = APIRouter(prefix="/benchmark", tags=["Benchmark"])
benchmark_service = BenchmarkService()


@router.post(
    "/run",
    response_model=BenchmarkResponse,
    summary="Run a full benchmark across selected models",
)
async def run_benchmark(request: BenchmarkRequest):
    """
    Runs a benchmark across all (or selected) models using the
    configured prompt bank. Saves results to results/ directory.

    This is a synchronous endpoint — it blocks until all runs complete.
    On a CPU-only system with 3 models × 5 prompts × 3 repeats,
    expect this to take 10–30 minutes.
    """
    try:
        result = await benchmark_service.run(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/results", summary="List saved benchmark result files")
async def list_results():
    """Returns all previously saved benchmark JSON files."""
    return benchmark_service.list_result_files()
