import json
import os
import sys
import glob
import logging
import asyncio
import time
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict

import httpx
from rouge_score import rouge_scorer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmarks.prompts import PROMPT_BANK, Prompt

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

OLLAMA_URL = "http://localhost:11434"
RESULTS_DIR = "results"
JUDGE_MODEL = "phi3:mini"  # smallest model = fastest judge


# Data structures
@dataclass
class QualityScore:
    model: str
    prompt_id: str
    prompt_category: str
    response: str

    # Layer 1 — keyword & rule-based
    keyword_score: float = 0.0  # 0–1  fraction of keywords matched
    length_score: float = 0.0  # 0–1  penalises too-short/too-long
    format_score: float = 0.0  # 0–1  follows instruction format?

    # Layer 2 — ROUGE
    rouge1_f: float = 0.0
    rougeL_f: float = 0.0

    # Layer 3 — LLM-as-Judge (0–5 each)
    judge_accuracy: float = 0.0
    judge_coherence: float = 0.0
    judge_completeness: float = 0.0
    judge_raw: str = ""  # raw judge response for transparency

    # Combined (weighted average, 0–10)
    combined_score: float = 0.0


@dataclass
class ModelQualitySummary:
    model: str
    prompts_evaluated: int
    avg_combined_score: float  # 0–10
    avg_keyword_score: float  # 0–1
    avg_rouge1: float
    avg_rougeL: float
    avg_judge_accuracy: float  # 0–5
    avg_judge_coherence: float
    avg_judge_completeness: float
    per_category: dict = field(default_factory=dict)


# Layer 1: Keyword & Rule-Based
def score_keywords(response: str, prompt: Prompt) -> float:
    """
    Fraction of expected keywords present in the response.
    Case-insensitive, partial match allowed (e.g. 'isolat' matches 'isolation').
    """
    if not prompt.expected_keywords:
        return 1.0
    resp_lower = response.lower()
    matched = sum(1 for kw in prompt.expected_keywords if kw.lower() in resp_lower)
    return round(matched / len(prompt.expected_keywords), 3)


def score_length(response: str, prompt: Prompt) -> float:
    """
    Penalises responses that are too short (likely truncated or refused)
    or absurdly long (likely hallucinating).

    Target ranges by category:
      factual      →  10–100 words
      reasoning    →  30–200 words
      coding       →  20–300 words
      summarisation→  40–200 words
      instruction  →  20–150 words
    """
    word_count = len(response.split())

    ranges = {
        "factual": (10, 100),
        "reasoning": (30, 200),
        "coding": (20, 300),
        "summarisation": (40, 200),
        "instruction": (20, 150),
    }
    lo, hi = ranges.get(prompt.category, (15, 200))

    if word_count < lo:
        # Under-length: linear penalty
        return round(word_count / lo, 3)
    elif word_count > hi:
        # Over-length: gradual penalty
        excess = word_count - hi
        return round(max(0.0, 1.0 - (excess / hi)), 3)
    else:
        return 1.0


def score_format(response: str, prompt: Prompt) -> float:
    """
    Checks whether the response follows any explicit format instruction
    in the prompt (numbered lists, bullet points, code blocks, etc.)
    """
    text = prompt.text.lower()
    resp = response.lower()
    score = 1.0

    if "numbered list" in text or "number" in text:
        # Expect at least two numbered items
        has_numbers = sum(
            1 for marker in ["1.", "2.", "3.", "1)", "2)", "3)"] if marker in resp
        )
        score = min(1.0, has_numbers / 2)

    elif "bullet" in text:
        has_bullets = sum(1 for m in ["•", "-", "*"] if m in resp)
        score = 1.0 if has_bullets >= 2 else 0.4

    elif "python" in text or "function" in text or "def " in text:
        # Code should contain a def block and ideally a return statement
        has_def = 1.0 if "def " in resp else 0.0
        has_return = 0.5 if "return" in resp else 0.0
        score = min(1.0, has_def + has_return * 0.5)

    elif "two sentence" in text or "exactly" in text:
        # Instruction-following: model should obey constraints
        sentences = [s.strip() for s in resp.split(".") if s.strip()]
        if "two sentence" in text:
            score = 1.0 if len(sentences) <= 3 else 0.6
        elif "4 bullet" in text or "4 point" in text:
            score = 1.0 if 3 <= len(sentences) <= 6 else 0.5

    elif "translate" in text:
        # French translation: check for common French words
        french_markers = [
            "bonjour",
            "comment",
            "vous",
            "allez",
            "aujourd",
            "je",
            "le",
            "la",
            "les",
        ]
        hits = sum(1 for w in french_markers if w in resp)
        score = min(1.0, hits / 2)

    return round(score, 3)


# Layer 2: ROUGE Scoring
def score_rouge(response: str, reference: str) -> Dict[str, float]:
    """
    ROUGE-1: unigram overlap  (how many words match?)
    ROUGE-L: longest common subsequence  (how well does order match?)
    Both are F1 scores: balance between precision and recall.
    """
    if not reference or not response:
        return {"rouge1_f": 0.0, "rougeL_f": 0.0}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, response)
    return {
        "rouge1_f": round(scores["rouge1"].fmeasure, 3),
        "rougeL_f": round(scores["rougeL"].fmeasure, 3),
    }


# Layer 3: LLM-as-Judge
JUDGE_PROMPT_TEMPLATE = """You are a strict but fair evaluator of AI responses.

Question asked: {question}

Model's response: {response}

Score the response on each of these three criteria.
Reply with ONLY a JSON object — no explanation, no markdown, just raw JSON.

{{
  "accuracy": <integer 0-5>,
  "coherence": <integer 0-5>,
  "completeness": <integer 0-5>,
  "reasoning": "<one sentence explaining your scores>"
}}

Scoring guide:
- accuracy:     5=fully correct, 4=mostly correct, 3=partially correct,
                2=mostly wrong, 1=wrong, 0=no meaningful answer
- coherence:    5=clear and well-structured, 3=understandable but messy,
                1=hard to follow, 0=incoherent
- completeness: 5=fully addresses the question, 3=partially addresses it,
                1=barely addresses it, 0=does not address it
"""


async def llm_judge_score(
    question: str,
    response: str,
    timeout: int = 60,
) -> Dict:
    """
    Sends the question + response to Phi-3 Mini for quality scoring.
    Returns a dict with accuracy, coherence, completeness (0–5 each).
    Falls back to zeros if the judge call fails.
    """
    if not response.strip():
        return {
            "accuracy": 0,
            "coherence": 0,
            "completeness": 0,
            "reasoning": "empty response",
            "raw": "",
        }

    prompt = JUDGE_PROMPT_TEMPLATE.format(question=question, response=response[:800])
    payload = {
        "model": JUDGE_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,  # deterministic judging
            "num_predict": 150,
            "num_ctx": 2048,
            "num_thread": 6,
            "num_gpu": 0,
        },
    }

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=10.0, read=float(timeout), write=10.0, pool=5.0
            )
        ) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()

        # Strip markdown fences if the model added them
        clean = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)

        return {
            "accuracy": min(5, max(0, int(parsed.get("accuracy", 0)))),
            "coherence": min(5, max(0, int(parsed.get("coherence", 0)))),
            "completeness": min(5, max(0, int(parsed.get("completeness", 0)))),
            "reasoning": parsed.get("reasoning", ""),
            "raw": raw,
        }
    except json.JSONDecodeError:
        logger.warning(f"Judge returned non-JSON: {raw[:100]}")
        return {
            "accuracy": 0,
            "coherence": 0,
            "completeness": 0,
            "reasoning": "parse error",
            "raw": raw,
        }
    except Exception as e:
        logger.error(f"Judge call failed: {e}")
        return {
            "accuracy": 0,
            "coherence": 0,
            "completeness": 0,
            "reasoning": f"error: {e}",
            "raw": "",
        }


# Combined score
def compute_combined_score(qs: QualityScore) -> float:
    """
    Weighted combination of all three layers, scaled to 0–10.

    Weights (tuned for a CPU benchmark project):
      keyword_score  × 0.15  (0–1  → contributes up to 1.5 pts)
      length_score   × 0.05  (0–1  → contributes up to 0.5 pts)
      format_score   × 0.10  (0–1  → contributes up to 1.0 pts)
      rouge1_f       × 0.10  (0–1  → contributes up to 1.0 pts)
      rougeL_f       × 0.10  (0–1  → contributes up to 1.0 pts)
      judge scores   × 0.50  (0–15 → normalised to 0–5 pts)
    """
    rule_component = (
        qs.keyword_score * 0.15 + qs.length_score * 0.05 + qs.format_score * 0.10
    ) * 10  # scale 0-0.3 → 0-3

    rouge_component = (
        qs.rouge1_f * 0.10 + qs.rougeL_f * 0.10
    ) * 10  # scale 0-0.2 → 0-2

    judge_component = (
        (qs.judge_accuracy + qs.judge_coherence + qs.judge_completeness)
        / 15.0
        * 5.0  # 0–15 → 0–5
    )

    combined = rule_component + rouge_component + judge_component
    return round(min(10.0, combined), 2)


# Evaluate a single run
async def evaluate_single(
    model: str,
    prompt: Prompt,
    response: str,
    use_judge: bool = True,
) -> QualityScore:

    qs = QualityScore(
        model=model,
        prompt_id=prompt.id,
        prompt_category=prompt.category,
        response=response,
    )

    # Layer 1
    qs.keyword_score = score_keywords(response, prompt)
    qs.length_score = score_length(response, prompt)
    qs.format_score = score_format(response, prompt)

    # Layer 2
    rouge = score_rouge(response, prompt.reference_answer)
    qs.rouge1_f = rouge["rouge1_f"]
    qs.rougeL_f = rouge["rougeL_f"]

    # Layer 3 (optional — skippable for quick eval)
    if use_judge:
        judge = await llm_judge_score(prompt.text, response)
        qs.judge_accuracy = judge["accuracy"]
        qs.judge_coherence = judge["coherence"]
        qs.judge_completeness = judge["completeness"]
        qs.judge_raw = judge.get("reasoning", "")

    qs.combined_score = compute_combined_score(qs)
    return qs


# Summarise quality across all prompts for a model
def summarise_quality(model: str, scores: List[QualityScore]) -> ModelQualitySummary:
    def avg(lst):
        return round(sum(lst) / len(lst), 3) if lst else 0.0

    categories = set(s.prompt_category for s in scores)
    per_cat = {}
    for cat in categories:
        cat_scores = [s for s in scores if s.prompt_category == cat]
        per_cat[cat] = {
            "avg_combined": avg([s.combined_score for s in cat_scores]),
            "avg_keyword": avg([s.keyword_score for s in cat_scores]),
            "avg_rouge1": avg([s.rouge1_f for s in cat_scores]),
            "avg_judge_acc": avg([s.judge_accuracy for s in cat_scores]),
            "count": len(cat_scores),
        }

    return ModelQualitySummary(
        model=model,
        prompts_evaluated=len(scores),
        avg_combined_score=avg([s.combined_score for s in scores]),
        avg_keyword_score=avg([s.keyword_score for s in scores]),
        avg_rouge1=avg([s.rouge1_f for s in scores]),
        avg_rougeL=avg([s.rougeL_f for s in scores]),
        avg_judge_accuracy=avg([s.judge_accuracy for s in scores]),
        avg_judge_coherence=avg([s.judge_coherence for s in scores]),
        avg_judge_completeness=avg([s.judge_completeness for s in scores]),
        per_category=per_cat,
    )


# Main evaluator runner
async def run_evaluation(
    benchmark_json_path: str,
    use_judge: bool = True,
    save: bool = True,
) -> List[ModelQualitySummary]:

    with open(benchmark_json_path, encoding="utf-8") as f:
        data = json.load(f)

    # Build a lookup from prompt_id → Prompt object
    prompt_lookup = {p.id: p for p in PROMPT_BANK}

    # Group runs by model, use only the first repeat of each prompt
    # (avoids inflating scores with repeated identical responses)
    seen: set = set()
    runs_to_eval = []
    for run in data["runs"]:
        if not run["success"] or run["is_warmup"]:
            continue
        key = (run["model"], run["prompt_id"])
        if key in seen:
            continue
        seen.add(key)
        runs_to_eval.append(run)

    logger.info(
        f"Evaluating {len(runs_to_eval)} unique runs "
        f"({'with' if use_judge else 'without'} LLM judge)"
    )

    all_scores: List[QualityScore] = []
    model_scores: Dict[str, List[QualityScore]] = {}

    for i, run in enumerate(runs_to_eval):
        prompt_id = run["prompt_id"]
        if prompt_id not in prompt_lookup:
            logger.warning(f"Prompt {prompt_id} not in PROMPT_BANK — skipping")
            continue

        prompt = prompt_lookup[prompt_id]
        model = run["model"]

        logger.info(f"[{i+1}/{len(runs_to_eval)}] " f"{model[:20]:20s} | {prompt_id}")

        score = await evaluate_single(
            model=model,
            prompt=prompt,
            response=run["response"],
            use_judge=use_judge,
        )
        all_scores.append(score)
        model_scores.setdefault(model, []).append(score)

        # Brief pause to avoid hammering Ollama with judge calls
        if use_judge:
            await asyncio.sleep(0.3)

    # Compute per-model summaries
    summaries = [
        summarise_quality(model, scores) for model, scores in model_scores.items()
    ]

    # Print results
    _print_quality_table(summaries)

    # Save
    if save:
        base = benchmark_json_path.replace(".json", "")
        out_path = f"{base}_quality.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summaries": [asdict(s) for s in summaries],
                    "scores": [asdict(s) for s in all_scores],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        logger.info(f"Quality results saved → {out_path}")

    return summaries


def _print_quality_table(summaries: List[ModelQualitySummary]):
    print(f"\n{'═' * 72}")
    print("  QUALITY EVALUATION RESULTS  (scale 0–10)")
    print(f"{'═' * 72}")
    print(
        f"  {'Model':<32} {'Combined':>9} "
        f"{'Keyword':>8} {'ROUGE-1':>8} {'Judge':>7}"
    )
    print(f"  {'─' * 68}")
    for s in summaries:
        judge_avg = round(
            (s.avg_judge_accuracy + s.avg_judge_coherence + s.avg_judge_completeness)
            / 3,
            2,
        )
        print(
            f"  {s.model:<32} "
            f"{s.avg_combined_score:>8.2f} "
            f"{s.avg_keyword_score:>8.3f} "
            f"{s.avg_rouge1:>8.3f} "
            f"{judge_avg:>6.2f}/5"
        )
    print(f"{'═' * 72}\n")

    print("  Per-category combined scores:")
    print(f"  {'─' * 68}")
    for s in summaries:
        print(f"\n  {s.model}")
        for cat, stats in s.per_category.items():
            print(
                f"    {cat:<18} "
                f"combined={stats['avg_combined']:.2f}  "
                f"keyword={stats['avg_keyword']:.2f}  "
                f"rouge1={stats['avg_rouge1']:.2f}"
            )


# Entry point
if __name__ == "__main__":
    import glob

    # Auto-load the most recent benchmark result
    files = sorted(
        glob.glob(f"{RESULTS_DIR}/benchmark_*.json"),
        reverse=True,
    )
    # Exclude quality output files
    files = [f for f in files if "_quality" not in f]

    if not files:
        print("No benchmark results found. Run benchmark.py first.")
        sys.exit(1)

    latest = files[0]
    print(f"Evaluating: {latest}")

    # Set use_judge=False for a quick 2-minute eval without LLM scoring
    # Set use_judge=True  for full evaluation (~20 min, uses phi3:mini)
    asyncio.run(run_evaluation(latest, use_judge=True))
