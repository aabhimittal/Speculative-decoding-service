"""Prompt-domain classification.

The scheduler's unit of learning is (domain, draft): acceptance rates are
tracked per domain so the bandit can learn *which draft for which prompt*.
The classifier here is a cheap heuristic on purpose — it runs on the request
hot path before a single model forward. Swap in a learned router by
implementing `classify(prompt) -> str` with the same domain vocabulary.
"""

from __future__ import annotations

import re

DOMAINS = ("code", "math", "science", "multilingual", "chat", "general")

_CODE_RE = re.compile(
    r"(\bdef \w+\(|\bclass \w+|\bimport \w+|\breturn\b|```|\bfunction\b|"
    r"[{};]\s*$|=>|\bpublic\b|\bvoid\b|#include|\bSELECT\b.+\bFROM\b)",
    re.MULTILINE | re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"(\bsolve\b|\bintegral\b|\bderivative\b|\bequation\b|\btheorem\b|\bproof\b|"
    r"\d+\s*[-+*/^=]\s*\d+|\bsum of\b|\bprobability\b|\bmatrix\b)",
    re.IGNORECASE,
)
_SCIENCE_RE = re.compile(
    r"(\bphysics\b|\bchemistry\b|\bbiology\b|\bmolecule\b|\bquantum\b|\bprotein\b|"
    r"\benzyme\b|\bgenome\b|\bneuron\b|\bthermodynamic|\bexperiment\b)",
    re.IGNORECASE,
)
_CHAT_RE = re.compile(
    r"^(hi|hey|hello|thanks|please|can you|could you|what do you think|tell me about)",
    re.IGNORECASE,
)


def classify(prompt: str) -> str:
    """Map a prompt to one of DOMAINS."""
    text = prompt.strip()
    if not text:
        return "general"
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    if non_ascii / max(len(text), 1) > 0.15:
        return "multilingual"
    if _CODE_RE.search(text):
        return "code"
    if _MATH_RE.search(text):
        return "math"
    if _SCIENCE_RE.search(text):
        return "science"
    if _CHAT_RE.search(text):
        return "chat"
    return "general"
