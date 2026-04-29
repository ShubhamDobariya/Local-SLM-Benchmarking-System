import requests
import json
import sys

OLLAMA_URL = "http://localhost:11434"
MODELS_TO_CHECK = ["phi3:mini", "mistral:7b-instruct-q4_0", "llama3:8b-instruct-q4_0"]


def check_ollama_running():
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            print("✓ Ollama is running")
            return True
        else:
            print(f"✗ Ollama returned status {response.status_code}")
            return False
    except requests.ConnectionError:
        print("✗ Cannot connect to Ollama. Is it running?")
        print("  → Run: ollama serve")
        return False


def check_models_available():
    response = requests.get(f"{OLLAMA_URL}/api/tags")
    available = [m["name"] for m in response.json().get("models", [])]

    all_found = True
    for model in MODELS_TO_CHECK:
        if model in available:
            print(f"✓ Model found: {model}")
        else:
            print(f"✗ Model missing: {model}  → Run: ollama pull {model}")
            all_found = False
    return all_found


def test_quick_inference():
    print("\nTesting inference with phi3:mini (this takes ~15 seconds)...")
    payload = {
        "model": "phi3:mini",
        "prompt": "Say hello in one word.",
        "stream": False,
    }
    try:
        response = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=60)
        result = response.json()
        print(f"✓ Inference test passed. Response: '{result['response'].strip()}'")
        return True
    except Exception as e:
        print(f"✗ Inference failed: {e}")
        return False


if __name__ == "__main__":
    print("=" * 40)
    print("  Local SLM App — Health Check")
    print("=" * 40 + "\n")

    ok = check_ollama_running()
    if not ok:
        sys.exit(1)

    check_models_available()
    test_quick_inference()

    print("\nAll checks done.")
