"""F102 word-level hypothesis overlap monitor; it warns and never blocks work."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.IGNORECASE)
DEFAULT_THRESHOLD = 0.7


def tokenize_hypothesis(text: str) -> set[str]:
    """Lowercase word tokens; retain numbers/provenance tags and use no stopword filtering."""
    return {token.casefold() for token in TOKEN_PATTERN.findall(text)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def analyze_hypotheses(documents: Sequence[tuple[str, str]], threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Input ordered oldest-to-newest; compare each document to up to its prior three."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    tokenized = [(name, tokenize_hypothesis(text)) for name, text in documents]
    rows = []
    high_flags: list[bool] = []
    for index, (name, tokens) in enumerate(tokenized):
        comparisons = []
        for previous_name, previous_tokens in tokenized[max(0, index - 3) : index]:
            score = jaccard(tokens, previous_tokens)
            comparisons.append({"experiment": previous_name, "jaccard": score, "above_threshold": score > threshold})
        is_high = any(item["above_threshold"] for item in comparisons)
        high_flags.append(is_high)
        rows.append(
            {"experiment": name, "token_count": len(tokens), "comparisons": comparisons, "high_overlap": is_high}
        )
    consecutive = len(high_flags) >= 2 and high_flags[-1] and high_flags[-2]
    return {
        "threshold": threshold,
        "tokenization": "lowercase word-level unique tokens; no stopwords removed; numeric tokens retained",
        "rows": rows,
        "force_different_strategy_arm": consecutive,
        "warning": "two consecutive experiments exceed 0.7 Jaccard against any of their previous three"
        if consecutive
        else None,
    }


def scan_experiment_hypotheses(repository_root: Path, threshold: float = DEFAULT_THRESHOLD) -> dict:
    experiments = repository_root / "experiments"
    documents = []
    if experiments.is_dir():
        for folder in sorted(path for path in experiments.iterdir() if path.is_dir()):
            path = folder / "hypothesis.md"
            if path.is_file():
                documents.append((folder.name, path.read_text(encoding="utf-8")))
    return analyze_hypotheses(documents, threshold)
