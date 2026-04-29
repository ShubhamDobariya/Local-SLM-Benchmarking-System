from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    model: str = Field(
        ...,
        description="Ollama model name, e.g. 'phi3:mini'.",
        examples=["phi3:mini", "mistral:7b-instruct-q4_0", "llama3:8b-instruct-q4_0"],
    )

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The user prompt to send to the model",
        example="Explain recursion in simple terms.",
    )

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Controls randomness. Lower = more deterministic.",
    )
    max_tokens: Optional[int] = Field(
        default=512, ge=1, le=4096, description="Maximum tokens in the response."
    )
    stream: bool = Field(
        default=False, description="If true, response streams token by token."
    )


class ChatResponse(BaseModel):
    model: str
    prompt: str
    response: str
    tokens_generated: int
    tokens_per_second: float
    response_time_seconds: float
    success: bool = True
    error: Optional[str] = None
