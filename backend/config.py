from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # Ollama
    ollama_base_url: str = "http://localhost:11434"

    # Available models (loaded from .env or defaults)
    model_phi3: str = "phi3:mini"
    model_mistral: str = "mistral:7b-instruct-q4_0"
    model_llama3: str = "llama3:8b-instruct-q4_0"

    # FastAPI
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = True

    # Benchmark
    benchmark_timeout: int = 120
    benchmark_repeat: int = 3

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()


def get_available_models() -> List[str]:
    """Returns the list of all configured model names."""
    return [
        settings.model_phi3,
        settings.model_mistral,
        settings.model_llama3,
    ]
