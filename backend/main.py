import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import chat, models, benchmark
from backend.config import settings
from contextlib import asynccontextmanager
from backend.services.ollama_client import ollama_client


# Configure logging once, here, at startup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up — checking Ollama connection...")
    is_up = await ollama_client.health_check()
    if is_up:
        logger.info("Ollama is reachable.")
        # Warm up only the smallest model on startup to save RAM.
        # Larger models are loaded on first request.
        logger.info(f"Pre-warming {settings.model_phi3}...")
        await ollama_client.warmup(settings.model_phi3)
    else:
        logger.warning(
            "Ollama not reachable at startup. " "Start it with: ollama serve"
        )
    yield
    # Shutdown
    logger.info("Shutting down.")


app = FastAPI(
    title="Local SLM App",
    lifespan=lifespan,
    description=(
        "A production-quality API for running and benchmarking "
        "local LLMs with Ollama. Supports Phi-3 Mini, Mistral 7B, "
        "and LLaMA 3 8B."
    ),
    version="1.0.0",
    docs_url="/docs",  # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",  # ReDoc UI at http://localhost:8000/redoc
)

# CORS — allow all origins in development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register all routers
app.include_router(chat.router)
app.include_router(models.router)
app.include_router(benchmark.router)


@app.get("/", tags=["Health"])
async def root():
    return {
        "app": "Local SLM App",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "configured_models": [
            settings.model_phi3,
            settings.model_mistral,
            settings.model_llama3,
        ],
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}
