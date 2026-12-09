"""Tokenize a prompt with SentencePiece and output token ids and pieces as JSON.

Follows the GUI runner contract (INTERFACES.md section 1):
- thin python -m tools.ffn_observatory.gui.runners.<name> wrapper;
- argparse;
- print machine-readable result to stdout;
- exit 2 on error with a one-line message on stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prompt Lab tokenization preview")
    parser.add_argument("--prompt", type=str, default="", help="Prompt text to tokenize")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("datasets/stage3_tok_v1/tok_v1.model"),
        help="Path to SentencePiece model file",
    )
    args = parser.parse_args(argv)

    tokenizer_path = args.tokenizer.resolve() if args.tokenizer.is_absolute() else (Path.cwd() / args.tokenizer).resolve()
    if not tokenizer_path.is_file():
        sys.stderr.write(f"Tokenizer not found: {args.tokenizer}\n")
        return 2

    prompt = args.prompt
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read()

    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        token_ids = sp.encode(prompt)
        pieces = [sp.id_to_piece(tid) for tid in token_ids]
    except Exception as error:  # noqa: BLE001
        sys.stderr.write(f"Tokenization failed: {error}\n")
        return 2

    result = {
        "prompt": prompt,
        "tokenizer": str(args.tokenizer),
        "token_ids": token_ids,
        "pieces": pieces,
        "token_count": len(token_ids),
    }
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
