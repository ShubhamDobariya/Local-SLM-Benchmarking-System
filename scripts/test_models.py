import asyncio
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.services.ollama_client import OllamaClient
from backend.schemas.chat import ChatRequest

MODELS = [
    "phi3:mini",
    "mistral:7b-instruct-q4_0",
    "llama3:8b-instruct-q4_0",
]

TEST_PROMPTS = [
    ("quick", "Reply with one word: what colour is the sky?"),
    ("medium", "In two sentences, explain what an API is."),
    ("code", "Write a Python function that returns the factorial of n."),
]


async def test_model(client: OllamaClient, model: str):
    print(f"\n{'─' * 50}")
    print(f"  Model: {model}")
    print(f"{'─' * 50}")

    # Warmup pass — measures cold-start time separately
    print("  [warmup] sending dummy prompt...")
    t0 = time.time()
    warmed = await client.warmup(model)
    print(f"  [warmup] done in {time.time() - t0:.1f}s  success={warmed}")

    for label, prompt in TEST_PROMPTS:
        req = ChatRequest(
            model=model,
            prompt=prompt,
            temperature=0.1,
            max_tokens=150,
            stream=False,
        )
        result = await client.generate(req)

        if result.success:
            preview = result.response[:80].replace("\n", " ")
            print(
                f"  [{label:6s}] "
                f"{result.response_time_seconds:.2f}s | "
                f"{result.tokens_per_second:.1f} tok/s | "
                f"{result.tokens_generated} tokens | "
                f'"{preview}..."'
            )
        else:
            print(f"  [{label:6s}] FAILED: {result.error}")


async def main():
    client = OllamaClient()

    print("Checking Ollama connection...")
    if not await client.health_check():
        print("ERROR: Ollama not running. Start it with: ollama serve")
        sys.exit(1)
    print("Ollama is up.\n")

    for model in MODELS:
        await test_model(client, model)

    print(f"\n{'═' * 50}")
    print("All model tests complete.")


if __name__ == "__main__":
    asyncio.run(main())
