"""F96: compare training tokenization with R1 runtime result injection."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from tools.ffn_observatory.research.tokenization_parity import (
    compare_conversation_encodings,
    render_side_by_side,
)
from train.stage3_dataset import (
    CALC_SPAN_RE,
    DEFAULT_TOKENIZER_PATH,
    encode_conversation_with_bot_and_calc_mask,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FEATURES_PATH = ROOT / "agent_state/ffn_observatory/FEATURES.json"

WHITELIST_VERSION = "r96-injection-whitelist-v1"
WHITELISTS: dict[str, frozenset[str]] = {
    "r96-injection-whitelist-v1": frozenset({
        "o33-parity-v1:leading_space_929_before_calc_result",
    }),
}


def is_whitelisted_difference(diff: dict[str, Any], whitelist_version: str = WHITELIST_VERSION) -> bool:
    """Return True if diff classification matches the intentional differences whitelist."""
    allowed = WHITELISTS.get(whitelist_version)
    if allowed is None:
        raise ValueError(f"unknown whitelist_version {whitelist_version!r}; known: {sorted(WHITELISTS)}")
    classification = diff.get("classification")
    if classification is None:
        if diff.get("status") == "only_training" and diff.get("training_token_id") == 929:
            classification = "o33-parity-v1:leading_space_929_before_calc_result"
        else:
            classification = "unexplained_difference"
    return classification in allowed


def feature_match() -> dict[str, Any] | None:
    catalog = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    return next((f for f in catalog["features"] if f.get("id") == "R96" and
                 "Injection parity diff for training data" in f.get("title", "")), None)


def compare_row(row: dict[str, Any], processor: Any, row_index: int) -> dict[str, Any]:
    encoded = encode_conversation_with_bot_and_calc_mask(row, processor)
    parity = compare_conversation_encodings(row, processor)
    runtime_ids = parity["runtime_token_ids"]
    training_ids = parity["training_token_ids"]
    # Each token's aligned training loss mask is available; runtime-origin distinction is
    # represented as a mode label because training examples have no runtime origin metadata.
    masks = list(encoded.loss_mask)
    return {
        "row_index": row_index,
        "training_tokens": training_ids,
        "runtime_tokens": runtime_ids,
        "differences": parity["differences"],
        "classified_differences": parity.get("classified_differences", parity["differences"]),
        "training_loss_mask": masks,
        "training_origins": ["training-corpus"] * len(training_ids),
        "runtime_origins": ["runtime-injected-result-or-shared-context"] * len(runtime_ids),
        "calc_spans": sum(1 for turn in row["turns"] if turn["role"] == "bot"
                           for _ in CALC_SPAN_RE.finditer(turn["text"])),
    }


def audit_rows(
    rows: list[dict[str, Any]],
    processor: Any,
    *,
    whitelist_version: str = WHITELIST_VERSION,
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    counts["rows_with_intentional_difference"] = 0
    counts["rows_with_unintentional_difference"] = 0
    type_counts: Counter[str] = Counter()
    token_denominators: Counter[str] = Counter()
    token_denominators["intentional_differences"] = 0
    token_denominators["unintentional_differences"] = 0
    examples = []
    row_reports = []
    for index, row in enumerate(rows):
        report = compare_row(row, processor, index)
        row_reports.append(report)
        diffs = report["differences"]
        counts["rows"] += 1
        has_calc = report["calc_spans"] > 0
        has_diff = bool(diffs)
        has_intentional = has_diff and all(is_whitelisted_difference(d, whitelist_version) for d in diffs)
        has_unintentional = any(not is_whitelisted_difference(d, whitelist_version) for d in diffs)

        counts["rows_with_calc"] += int(has_calc)
        counts["rows_with_any_difference"] += int(has_diff)
        counts["rows_with_intentional_difference"] += int(has_intentional)
        counts["rows_with_unintentional_difference"] += int(has_unintentional)
        counts["rows_with_calc_difference"] += int(has_diff and has_calc)
        counts["rows_without_calc"] += int(not has_calc)
        counts["rows_without_calc_difference"] += int(not has_diff and not has_calc)

        token_denominators["training_tokens"] += len(report["training_tokens"])
        token_denominators["runtime_tokens"] += len(report["runtime_tokens"])
        token_denominators["difference_records"] += len(diffs)

        for diff in diffs:
            type_counts[diff["status"]] += 1
            if is_whitelisted_difference(diff, whitelist_version):
                token_denominators["intentional_differences"] += 1
            else:
                token_denominators["unintentional_differences"] += 1

        if diffs and len(examples) < 20:
            examples.append(report)

    is_parity_clean = token_denominators["unintentional_differences"] == 0
    return {
        "counts": dict(counts),
        "token_denominators": dict(token_denominators),
        "difference_types": dict(type_counts),
        "whitelist_version": whitelist_version,
        "is_parity_clean": is_parity_clean,
        "examples": examples,
        "row_reports": row_reports,
    }


def render_markdown(summary: dict[str, Any], source: Path, row_count: int) -> str:
    feature = feature_match()
    spec = (f"R96: {feature['title']} ({feature['spec_section']})" if feature else "no spec")
    c = summary["counts"]
    t = summary["token_denominators"]
    lines = [
        "# R1′ training/runtime injection parity (F96)",
        "",
        "Tool/spec match: " + spec,
        "",
        ("The runtime reference is R1: encode the result and strip token ID 929 only when it is the first token. "
        "Training sequences use the real `encode_conversation_with_bot_and_calc_mask` path; the runtime sequence "
        "uses the existing O33 parity helper, which delegates result insertion to `encode_calc_result_tokens`."),
        "",
        ("[host-int] Inputs are the ignored local Stage 3 training snapshot and `tok_v1`; no selection, probe, or "
        "150-row eval data was read. Rows are zero-based line positions in the input JSONL."),
        "",
        f"[host-int] Source: `{source}` ({row_count} nonempty rows).",
        "",
        "## Row counts",
        "",
        "| Metric | Count / denominator |",
        "|---|---:|",
        f"| Rows compared | {c['rows']}/{row_count} |",
        f"| Rows with `<calc>` results | {c['rows_with_calc']}/{c['rows']} |",
        f"| Rows with any token difference | {c['rows_with_any_difference']}/{c['rows']} |",
        f"| Rows with intentional difference | {c.get('rows_with_intentional_difference', 0)}/{c['rows']} |",
        f"| Rows with unintentional difference | {c.get('rows_with_unintentional_difference', 0)}/{c['rows']} |",
        f"| Calc rows with difference | {c['rows_with_calc_difference']}/{c['rows_with_calc']} |",
        f"| No-calc rows matching | {c['rows_without_calc_difference']}/{c['rows_without_calc']} |",
        "",
        "## Token denominators",
        "",
        (f"[host-int] Training tokens: {t['training_tokens']}; runtime-style tokens: {t['runtime_tokens']}; "
         f"aligned difference records: {t['difference_records']}; "
         f"intentional differences: {t.get('intentional_differences', 0)}; "
         f"unintentional differences: {t.get('unintentional_differences', 0)}."),
        "",
        "## Whitelist of intentional differences",
        "",
        f"[host-int] Whitelist rule version: `{summary.get('whitelist_version', WHITELIST_VERSION)}`.",
        f"[host-int] Intentional token differences: {t.get('intentional_differences', 0)} / {t['difference_records']}.",
        f"[host-int] Parity clean (zero unexplained differences): `{summary.get('is_parity_clean', True)}`.",
        "",
        "## Difference types",
        "",
    ]
    if summary["difference_types"]:
        lines.extend(["| Type | Count |", "|---|---:|"])
        lines.extend(f"| `{kind}` | {count} |" for kind, count in sorted(summary["difference_types"].items()))
    else:
        lines.append("[host-int] No token differences.")
    lines.extend([
        "",
        "## Origin, mask, delimiter scope",
        "",
        ("[host-int] Delimiters and conversation segments pass through the identical real training segmentation in both "
        "streams; all differences are aligned by O33. The training loss mask is retained per token in each bounded "
        "example. Runtime-origin flags are `no spec` at token granularity in the current training data schema: the "
        "corpus stores text, not generation provenance. Accordingly, the report records stream-level origin labels "
        "and does not claim a token-level runtime-origin reconstruction. Loss-mask mismatch is not applicable to the "
        "runtime stream because runtime generation has no training loss mask."),
        "",
        "## Per-row context diff",
        "",
        ("[host-int] Each corpus row is included below. Context fields retain the complete token ID sequence; the diff "
         "field lists every aligned difference for that row. The detailed rendered examples afterward are capped at 20."),
        "",
        "| Row | Training context token IDs | Runtime-injected context token IDs | Difference flags |",
        "|---:|---|---|---|",
    ])
    for report in summary["row_reports"]:
        index = report["row_index"]
        diff = ", ".join(
            f"{d['status']}: train[{d['training_index']}]={d['training_token_id']} runtime[{d['runtime_index']}]={d['runtime_token_id']}"
            for d in report["differences"]
        ) or "match"
        lines.append(
            f"| {index} | `{report['training_tokens']}` | `{report['runtime_tokens']}` | {diff} |"
        )
    lines.extend([
        "",
        "## Bounded token-level examples",
        "",
    ])
    if not summary["examples"]:
        lines.append("[host-int] No mismatching rows; no examples to display.")
    else:
        for report in summary["examples"]:
            lines.extend([
                f"### Row {report['row_index']}",
                "",
                f"[host-int] Training context: `{report['training_tokens']}`",
                "",
                f"[host-int] Runtime-injected context: `{report['runtime_tokens']}`",
                "",
                "```text",
                render_side_by_side(report["training_tokens"], report["runtime_tokens"]),
                "```",
                "",
                f"[host-int] Difference records: `{json.dumps(report['differences'], sort_keys=True)}`",
                "",
            ])
    lines.append("[host-int] The 20-example cap bounds output size; aggregate counts cover every row.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="training JSONL; source remains read-only")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--whitelist-version", type=str, default=WHITELIST_VERSION)
    parser.add_argument("--max-rows", type=int, default=None, help="maximum rows to evaluate")
    parser.add_argument("--strict", action="store_true", help="fail if any unintentional difference is found")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    raw_lines = [line for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_rows is not None:
        raw_lines = raw_lines[:args.max_rows]
    rows = [json.loads(line) for line in raw_lines]
    summary = audit_rows(rows, processor, whitelist_version=args.whitelist_version)
    args.output.write_text(render_markdown(summary, args.jsonl, len(rows)), encoding="utf-8")
    payload = {
        "counts": summary["counts"],
        "token_denominators": summary["token_denominators"],
        "difference_types": summary["difference_types"],
        "whitelist_version": summary["whitelist_version"],
        "is_parity_clean": summary["is_parity_clean"],
    }
    print(json.dumps(payload, sort_keys=True))
    if args.strict and not summary["is_parity_clean"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
