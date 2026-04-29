from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
import logging

from backend.schemas.chat import ChatRequest, ChatResponse
from backend.services.ollama_client import ollama_client
from backend.config import get_available_models


router = APIRouter(prefix="/chat", tags=["Chat"])
logger = logging.getLogger(__name__)


@router.post(
    "/",
    response_model=ChatResponse,
    summary="Generate a response from the specified model",
)
async def chat(request: ChatRequest):
    """
    Send a prompt to any configured Ollama model and receive a complete response.

    - **model**: must be one of the configured model names
    - **prompt**: your question or instruction
    - **temperature**: 0.0 = deterministic, 1.0 = creative
    - **stream**: set to true to use the /chat/stream endpoint instead
    """
    # Validate model name against our configured list
    available = get_available_models()
    if request.model not in available:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' is not available. Choose from: {available}",
        )

    logger.info(
        f"Chat request: model={request.model}, " f"prompt_length={len(request.prompt)}"
    )

    result = await ollama_client.generate(request)

    if not result.success:
        raise HTTPException(
            status_code=503, detail=f"Model inference failed: {result.error}"
        )

    return result


@router.post("/stream", summary="Stream a response token by token")
async def chat_stream(request: ChatRequest):
    """
    Same as /chat but streams tokens as they are generated.
    Returns a text/event-stream response for real-time display.
    """
    available = get_available_models()
    if request.model not in available:
        raise HTTPException(
            status_code=400, detail=f"Model '{request.model}' not configured."
        )

    async def token_generator():
        async for token in ollama_client.generate_stream(request):
            # Server-Sent Events format
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
