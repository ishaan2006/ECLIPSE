"""O74 token weight inspector: each target's n-gram, prior exposure f, normalisation, floor and E040b weight [host].

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.token_weight_view --input weights_input.json

Input JSON: {"sequence": [token ids], "history": [[token ids], ...], "n": 2, "floor": 0.05, "padding_token_id": null}
Token IDs are passed directly; no tokenizer is loaded. The history must hold training data only.
No optimizer, model or checkpoint is touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train.e040_weights import token_repetition_weights

NORMALISATION = "1/(1+f), floored"


def build_token_weight_rows(
    sequence: list[int],
    history_sequences: list[list[int]],
    n: int,
    floor: float,
    padding_token_id: int | None = None,
) -> list[dict]:
    weight_rows = token_repetition_weights(sequence, history_sequences, n=n, floor=floor, padding_token_id=padding_token_id)
    return [
        {
            "position": row["position"],
            "target_token_id": int(sequence[row["position"]]),
            "ngram": row["ngram"],
            "n": n,
            "f": row["prior_occurrences"],
            "normalisation": NORMALISATION,
            "floor": floor,
            "weight": row["weight"],
        }
        for row in weight_rows
    ]


def render_token_weight_table(rows: list[dict]) -> str:
    header = f"{'position':>8}  {'target':>7}  {'ngram':<24}  {'n':>2}  {'f':>5}  {'floor':>6}  {'weight':>8}  normalisation"
    lines = ["Token weights [host]", header, "-" * len(header)]
    for row in rows:
        ngram_text = "-" if row["ngram"] is None else ",".join(str(token) for token in row["ngram"])
        f_text = "-" if row["f"] is None else str(row["f"])
        lines.append(
            f"{row['position']:>8}  {row['target_token_id']:>7}  {ngram_text:<24}  {row['n']:>2}  {f_text:>5}  "
            f"{row['floor']:>6.3f}  {row['weight']:>8.4f}  {row['normalisation']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Show E040b token weights for one sequence [host].")
    parser.add_argument("--input", type=Path, required=True)
    arguments = parser.parse_args()
    document = json.loads(arguments.input.read_text(encoding="utf-8"))
    rows = build_token_weight_rows(
        document["sequence"],
        document.get("history", []),
        n=int(document["n"]),
        floor=float(document["floor"]),
        padding_token_id=document.get("padding_token_id"),
    )
    print(render_token_weight_table(rows))


if __name__ == "__main__":
    main()
