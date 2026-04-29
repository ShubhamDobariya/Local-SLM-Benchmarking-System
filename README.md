# Local SLM App

A production-quality system for running, benchmarking, and evaluating
open-source Large Language Models **fully offline** using Ollama.

[![Python](https://img.shields.io/badge/Python-3.11-blue)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)]()
[![Ollama](https://img.shields.io/badge/Ollama-local-orange)]()
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)]()

## Models

| Model      | Size    | RAM    | Avg Latency | Tok/s | Quality    |
| ---------- | ------- | ------ | ----------- | ----- | ---------- |
| Phi-3 Mini | 3.8B Q4 | 2.3 GB | 19.8s       | 8.3   | 7.81/10    |
| Mistral 7B | 7B Q4   | 4.1 GB | 24.9s       | 4.5   | 8.72/10 ⭐ |
| LLaMA 3 8B | 8B Q4   | 4.7 GB | 42.4s       | 4.1   | 8.29/10    |

_Benchmarked on: Intel i7, 12 GB RAM, no GPU_

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/yourname/local-slm-app
cd local-slm-app
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Install Ollama and pull models
ollama pull phi3:mini
ollama pull mistral:7b-instruct-q4_0
ollama pull llama3:8b-instruct-q4_0

# 3. Start the API
uvicorn backend.main:app --reload --port 8000

# 4. Try it
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -d '{"model":"phi3:mini","prompt":"Explain recursion."}'

# 5. Launch dashboard
streamlit run dashboard/app.py
```

## Features

- **REST API** — `/chat`, `/chat/stream`, `/models`, `/benchmark`
- **Streaming** — Server-Sent Events for real-time token display
- **Benchmarking** — Latency, tok/s, memory across all models
- **Evaluation** — Keyword + ROUGE + LLM-as-judge quality scoring
- **Dashboard** — Interactive Streamlit visualisation of all results
- **100% offline** — Zero cloud dependency, full data privacy

## API Docs

Start the server and open: **http://localhost:8000/docs**

<!-- ## Project Report

See [docs/report.md](docs/report.md) for the full technical report
including methodology, results, and deployment recommendations. -->
