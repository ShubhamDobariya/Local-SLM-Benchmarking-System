from fastapi import APIRouter, HTTPException
from backend.services.ollama_client import ollama_client
from backend.config import get_available_models, settings


router = APIRouter(prefix="/models", tags=["Models"])


@router.get("/", summary="List all configured models")
async def list_configured_models():
    """Returns all models configured in this app's settings."""
    return {
        "configured_models": get_available_models(),
        "details": {
            "phi3": settings.model_phi3,
            "mistral": settings.model_mistral,
            "llama3": settings.model_llama3,
        },
    }


@router.get("/available", summary="List models actually loaded in Ollama")
async def list_available_models():
    """Queries Ollama directly to see which models are downloaded."""
    models = await ollama_client.list_models()
    if models is None:
        raise HTTPException(
            status_code=503, detail="Could not reach Ollama. Is it running?"
        )
    return {
        "ollama_models": [
            {
                "name": model.get("name"),
                "size_gb": round(model.get("size", 0) / 1_073_741_824, 2),
                "modified": model.get("modified_at"),
            }
            for model in models
        ]
    }


@router.get("/health", summary="Check if Ollama is reachable")
async def health():
    """Pings the Ollama server. Use this to verify the backend is connected."""
    is_up = await ollama_client.health_check()
    if not is_up:
        raise HTTPException(
            status_code=503,
            detail="Ollama server is not reachable at " f"{settings.ollama_base_url}",
        )
    return {"status": "ok", "ollama_url": settings.ollama_base_url}
