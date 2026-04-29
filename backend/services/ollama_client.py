import httpx
import time
import json
import asyncio
import logging
from typing import AsyncGenerator, Optional, Dict, Any

from backend.config import settings
from backend.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

# Retry configuration
MAX_RETRIES = 3  # total attempts before giving up
RETRY_BACKOFF = [1, 3, 5]  # seconds to wait before each retry
RETRYABLE_CODES = {429, 500, 502, 503, 504}  # HTTP codes worth retrying


class OllamaClient:
    """
    Production-grade async client for the Ollama local inference server.

    Key behaviours:
      - Retry with exponential-ish backoff on transient errors
      - Separate cold-start (load) latency from generation latency
      - CPU-optimised inference options for 12 GB RAM systems
      - Detailed structured logging for every request
    """

    def __init__(self):
        self.base_url = settings.ollama_base_url
        self.timeout = httpx.Timeout(
            connect=10.0,
            read=float(settings.benchmark_timeout),
            write=10.0,
            pool=5.0,
        )
        # Track which models are already warm (loaded in Ollama's RAM)
        self._warm_models: set = set()

    # CPU-optimised inference options
    def _build_options(self, request: ChatRequest) -> Dict[str, Any]:
        """
        Ollama 'options' block — these map directly to llama.cpp flags.
        Tuned for i7 CPU with 12 GB RAM and NO dedicated GPU.
        """
        return {
            "temperature": request.temperature,
            "num_predict": request.max_tokens,  # max tokens to generate
            # Context window: keep small to save RAM
            # Full 8192 context for Mistral/LLaMA3 uses ~1 GB extra RAM.
            # 2048 is plenty for chat + benchmarks and saves ~600 MB.
            "num_ctx": 2048,
            # CPU threads: i7 has 8 logical cores
            # Leave 2 for the OS and FastAPI. Using all 8 causes
            # scheduler thrashing and actually REDUCES tokens/second.
            "num_thread": 6,
            # Batch size: controls prompt processing speed
            # Lower = less peak RAM. 128 is safe for 12 GB systems.
            "num_batch": 128,
            # GPU layers: 0 = CPU only
            # Setting this to 0 prevents Ollama from attempting to use
            # the integrated GPU (which shares system RAM — counterproductive).
            "num_gpu": 0,
            # Mirostat sampling: stabilises output quality
            # Mirostat 2 adapts temperature dynamically. Better quality
            # than static temperature on CPU with limited context.
            "mirostat": 2,
        }

    # Core: generate with retry
    async def generate(self, request: ChatRequest) -> ChatResponse:
        """
        Sends a prompt to Ollama with automatic retry on transient failures.
        Returns a fully populated ChatResponse including timing breakdown.
        """
        last_error: Optional[str] = None

        for attempt in range(MAX_RETRIES):
            if attempt > 0:
                wait = RETRY_BACKOFF[min(attempt - 1, len(RETRY_BACKOFF) - 1)]
                logger.warning(
                    f"Retry {attempt}/{MAX_RETRIES - 1} for model "
                    f"'{request.model}' — waiting {wait}s"
                )
                await asyncio.sleep(wait)

            result = await self._attempt_generate(request, attempt)

            if result.success:
                # Mark model as warm after first successful call
                self._warm_models.add(request.model)
                return result

            # Only retry on transient errors, not on bad requests
            last_error = result.error
            if result.error and "400" in result.error:
                break  # bad request — no point retrying

        # All retries exhausted
        return ChatResponse(
            model=request.model,
            prompt=request.prompt,
            response="",
            tokens_generated=0,
            tokens_per_second=0.0,
            response_time_seconds=0.0,
            success=False,
            error=f"Failed after {MAX_RETRIES} attempts. Last error: {last_error}",
        )

    async def _attempt_generate(
        self, request: ChatRequest, attempt: int
    ) -> ChatResponse:
        """Single attempt at calling Ollama. Called by generate()."""
        is_cold_start = request.model not in self._warm_models

        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "options": self._build_options(request),
        }

        wall_start = time.time()

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )

                if response.status_code in RETRYABLE_CODES:
                    return ChatResponse(
                        model=request.model,
                        prompt=request.prompt,
                        response="",
                        tokens_generated=0,
                        tokens_per_second=0.0,
                        response_time_seconds=0.0,
                        success=False,
                        error=f"HTTP {response.status_code} (retryable)",
                    )
                response.raise_for_status()

            wall_elapsed = time.time() - wall_start
            data = response.json()

            # Extract Ollama's precise timing fields
            # All durations are in nanoseconds
            total_ns = data.get("total_duration", 0)
            load_ns = data.get("load_duration", 0)
            prompt_eval_ns = data.get("prompt_eval_duration", 0)
            eval_ns = data.get("eval_duration", 1)

            tokens_in = data.get("prompt_eval_count", 0)
            tokens_out = data.get("eval_count", 0)

            # tokens/sec from Ollama's own measurement (more accurate
            # than wall-clock because it excludes HTTP overhead)
            tps = tokens_out / (eval_ns / 1e9) if eval_ns > 0 else 0.0

            # True generation latency = total minus model loading time
            # (load_duration is zero for warm models)
            generation_latency_s = (total_ns - load_ns) / 1e9

            logger.info(
                f"[{request.model}] attempt={attempt + 1} "
                f"cold_start={is_cold_start} "
                f"wall={wall_elapsed:.2f}s "
                f"load={load_ns / 1e9:.2f}s "
                f"gen={generation_latency_s:.2f}s "
                f"tokens_in={tokens_in} tokens_out={tokens_out} "
                f"tps={tps:.1f}"
            )

            return ChatResponse(
                model=request.model,
                prompt=request.prompt,
                response=data.get("response", "").strip(),
                tokens_generated=tokens_out,
                tokens_per_second=round(tps, 2),
                # Report generation latency, not wall time —
                # this is what matters for fair model comparison
                response_time_seconds=round(generation_latency_s, 3),
                success=True,
            )

        except httpx.TimeoutException:
            logger.error(
                f"Timeout on model '{request.model}' "
                f"(>{settings.benchmark_timeout}s)"
            )
            return ChatResponse(
                model=request.model,
                prompt=request.prompt,
                response="",
                tokens_generated=0,
                tokens_per_second=0.0,
                response_time_seconds=float(settings.benchmark_timeout),
                success=False,
                error="Request timed out",
            )

        except httpx.ConnectError:
            logger.error("Cannot connect to Ollama — is it running?")
            return ChatResponse(
                model=request.model,
                prompt=request.prompt,
                response="",
                tokens_generated=0,
                tokens_per_second=0.0,
                response_time_seconds=0.0,
                success=False,
                error=f"Cannot connect to {self.base_url}. " f"Run: ollama serve",
            )

        except httpx.HTTPStatusError as e:
            return ChatResponse(
                model=request.model,
                prompt=request.prompt,
                response="",
                tokens_generated=0,
                tokens_per_second=0.0,
                response_time_seconds=0.0,
                success=False,
                error=f"HTTP {e.response.status_code}: {e.response.text[:200]}",
            )

        except Exception as e:
            logger.exception(f"Unexpected error calling Ollama: {e}")
            return ChatResponse(
                model=request.model,
                prompt=request.prompt,
                response="",
                tokens_generated=0,
                tokens_per_second=0.0,
                response_time_seconds=0.0,
                success=False,
                error=str(e),
            )

    # Streaming: yield tokens one by one
    async def generate_stream(self, request: ChatRequest) -> AsyncGenerator[str, None]:
        """
        Streams response tokens as they are generated by Ollama.
        Each yielded string is a single token or a small token chunk.
        """
        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": True,
            "options": self._build_options(request),
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/generate",
                    json=payload,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = chunk.get("response", "")
                        if token:
                            yield token
                        if chunk.get("done", False):
                            break

        except httpx.ConnectError:
            yield "[ERROR: Cannot connect to Ollama — run: ollama serve]"
        except httpx.TimeoutException:
            yield "[ERROR: Response timed out]"
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"[ERROR: {str(e)}]"

    # Warmup: pre-load a model to eliminate cold-start
    async def warmup(self, model: str) -> bool:
        """
        Sends a trivial prompt to force Ollama to load the model into RAM.
        Call this at app startup or before a benchmark run.
        Returns True if model loaded successfully.
        """
        logger.info(f"Warming up model: {model}")
        dummy = ChatRequest(
            model=model,
            prompt="Hi",
            temperature=0.0,
            max_tokens=1,
            stream=False,
        )
        result = await self._attempt_generate(dummy, attempt=0)
        if result.success:
            self._warm_models.add(model)
            logger.info(f"Warmup complete: {model}")
        else:
            logger.warning(f"Warmup failed for {model}: {result.error}")
        return result.success

    # Utility: list models
    async def list_models(self) -> list:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                return resp.json().get("models", [])
        except Exception as e:
            logger.error(f"list_models failed: {e}")
            return []

    # Utility: health check
    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False


# Shared singleton — import this in routers and services
ollama_client = OllamaClient()
