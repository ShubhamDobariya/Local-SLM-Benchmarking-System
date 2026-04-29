from dataclasses import dataclass, field
from typing import List


@dataclass
class Prompt:
    id: str
    category: str
    text: str
    expected_keywords: List[str]
    # Reference answer for ROUGE scoring (ideal, concise answer)
    reference_answer: str = ""


PROMPT_BANK: List[Prompt] = [
    Prompt(
        id="factual_1",
        category="factual",
        text="What is the capital of France?",
        expected_keywords=["paris"],
        reference_answer="The capital of France is Paris.",
    ),
    Prompt(
        id="factual_2",
        category="factual",
        text=("Explain the difference between RAM and ROM " "in two sentences."),
        expected_keywords=["ram", "rom", "volatile", "read"],
        reference_answer=(
            "RAM (Random Access Memory) is volatile memory used for "
            "temporary data storage while a computer is running. "
            "ROM (Read-Only Memory) is non-volatile memory that "
            "permanently stores firmware and cannot be easily modified."
        ),
    ),
    Prompt(
        id="reasoning_1",
        category="reasoning",
        text=(
            "A train travels at 60 km/h and needs to cover 210 km. "
            "How long will it take? Show your working."
        ),
        expected_keywords=["3.5", "3", "hours", "210", "60"],
        reference_answer=(
            "Time = Distance / Speed = 210 / 60 = 3.5 hours. "
            "The train will take 3.5 hours (3 hours and 30 minutes)."
        ),
    ),
    Prompt(
        id="reasoning_2",
        category="reasoning",
        text=(
            "If all roses are flowers and some flowers fade quickly, "
            "can we conclude all roses fade quickly? Explain why."
        ),
        expected_keywords=["no", "not", "cannot", "some"],
        reference_answer=(
            "No, we cannot conclude that all roses fade quickly. "
            "The fact that some flowers fade quickly does not mean "
            "all flowers do. Roses are a subset of flowers, but "
            "the premise only tells us about some flowers."
        ),
    ),
    Prompt(
        id="code_1",
        category="coding",
        text=(
            "Write a Python function called is_palindrome that "
            "returns True if a string is a palindrome, False otherwise. "
            "Include a docstring and two example calls."
        ),
        expected_keywords=[
            "def",
            "return",
            "is_palindrome",
            "true",
            "false",
            "docstring",
        ],
        reference_answer=(
            "def is_palindrome(s): "
            '"""Return True if s is a palindrome.""" '
            "return s == s[::-1]. "
            "Example: is_palindrome('racecar') returns True. "
            "is_palindrome('hello') returns False."
        ),
    ),
    Prompt(
        id="code_2",
        category="coding",
        text=(
            "Write a Python function that takes a list of numbers "
            "and returns only the even ones using list comprehension."
        ),
        expected_keywords=["def", "return", "%", "2", "for", "if"],
        reference_answer=(
            "def get_evens(numbers): " "return [n for n in numbers if n % 2 == 0]"
        ),
    ),
    Prompt(
        id="summarisation_1",
        category="summarisation",
        text=(
            "Summarise the key differences between SQL and NoSQL "
            "databases in exactly 4 bullet points."
        ),
        expected_keywords=["sql", "nosql", "schema", "structured", "scale"],
        reference_answer=(
            "SQL uses structured tables with fixed schemas. "
            "NoSQL supports flexible, unstructured data formats. "
            "SQL scales vertically; NoSQL scales horizontally. "
            "SQL enforces ACID transactions; NoSQL prioritises availability."
        ),
    ),
    Prompt(
        id="instruction_1",
        category="instruction",
        text=(
            "List exactly 3 advantages of using Docker containers. "
            "Format your answer as a numbered list."
        ),
        expected_keywords=["1", "2", "3", "container", "isolat", "portab"],
        reference_answer=(
            "1. Portability: containers run consistently across environments. "
            "2. Isolation: each container runs independently. "
            "3. Efficiency: containers share the OS kernel, using less RAM."
        ),
    ),
    Prompt(
        id="instruction_2",
        category="instruction",
        text=(
            "Translate the following to French: " "'Good morning, how are you today?'"
        ),
        expected_keywords=["bonjour", "comment", "vous"],
        reference_answer="Bonjour, comment allez-vous aujourd'hui?",
    ),
]


def get_prompts_by_category(category: str) -> List[Prompt]:
    return [p for p in PROMPT_BANK if p.category == category]


def get_all_prompts() -> List[Prompt]:
    return PROMPT_BANK
