"""E048 analysis: paired gates between decode modes, and constraint coverage of gold training expressions.

Run from the repository root: python -m experiments.E048_deployed_decode_mode.analysis --assets-root ~/TIG1
Reads runs/*.json (written by tools/measure_stage3_decode_modes.py). Writes results.csv and summary.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RUNS_DIRECTORY = EXPERIMENT_DIRECTORY / "runs"


def one_sided_sign_test_p(gains: int, losses: int) -> float:
    """Exact P(X >= gains) for X ~ Binomial(gains + losses, 1/2)."""
    discordant = gains + losses
    if discordant == 0:
        return 1.0
    return sum(math.comb(discordant, k) for k in range(gains, discordant + 1)) / 2 ** discordant


def load_run(name: str) -> dict | None:
    path = RUNS_DIRECTORY / f"{name}.json"
    if not path.is_file():
        return None
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["summary"]["partial_smoke_run"] or run["summary"]["rows"] != 133:
        raise ValueError(f"{path} is not a full 133-row run")
    return run


def paired(candidate: dict, incumbent: dict) -> dict:
    gains = losses = 0
    for new, old in zip(candidate["records"], incumbent["records"], strict=True):
        if new["row_index"] != old["row_index"] or new["gold_result"] != old["gold_result"]:
            raise ValueError("runs are not aligned row for row")
        gains += new["answer_correct"] and not old["answer_correct"]
        losses += old["answer_correct"] and not new["answer_correct"]
    p_value = one_sided_sign_test_p(gains, losses)
    return {"b": gains, "c": losses, "net": gains - losses, "p": p_value,
            "passes": gains - losses >= 5 and p_value < 0.1}


def gold_expression_coverage(assets_root: Path) -> dict:
    """Share of gold <calc> spans in the training rows (selection split excluded) that each mode accepts."""
    import sentencepiece as spm

    from reference.stage3_calc_constraint import (
        CALC_CLOSE_TOKEN_ID,
        CONSTRAINT_MODES,
        collect_context_numbers,
        expression_tokens_are_accepted,
    )
    from train.stage3_dataset import load_encoded_chat_jsonl, split_selection_rows_out_of_training

    processor = spm.SentencePieceProcessor(model_file=str(assets_root / "datasets/stage3_tok_v1/tok_v1.model"))
    examples = load_encoded_chat_jsonl(
        assets_root / "datasets/stage3_chat/train/chat_train_45tok.jsonl", processor, max_seq_len=128
    )
    training, selection = split_selection_rows_out_of_training(examples)
    accepted = dict.fromkeys(CONSTRAINT_MODES, 0)
    rejected_examples: dict[str, list[str]] = {mode: [] for mode in CONSTRAINT_MODES}
    spans = 0
    for example in training:
        token_ids = list(example.token_ids)
        for open_index, token_id in enumerate(token_ids):
            if token_id != 6:  # <calc>
                continue
            if CALC_CLOSE_TOKEN_ID not in token_ids[open_index:]:
                continue  # span cut by the 128-token training window
            close_index = token_ids.index(CALC_CLOSE_TOKEN_ID, open_index)
            expression = token_ids[open_index + 1 : close_index]
            context_numbers = collect_context_numbers(token_ids[:open_index])
            spans += 1
            for mode in CONSTRAINT_MODES:
                if expression_tokens_are_accepted(expression, context_numbers, mode):
                    accepted[mode] += 1
                elif len(rejected_examples[mode]) < 5:
                    rejected_examples[mode].append(processor.decode(expression))
    return {"training_rows": len(training), "selection_rows_excluded": len(selection), "gold_spans": spans,
            "accepted": accepted, "rejected_examples": rejected_examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets-root", type=Path, required=True)
    arguments = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=EXPERIMENT_DIRECTORY).decode().strip()
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows = []
    lines = ["# E048 summary", "", "Selection split, 133 rows. `[host-int]` for int8 and packed32, `[host]` for qat.", ""]
    lines += ["| Backend | Constraint | Prompt | Injection | Correct | Valid syntax | Repeated `</calc>` | Ended | Dead ends |",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for path in sorted(RUNS_DIRECTORY.glob("*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        if summary["partial_smoke_run"]:
            continue
        variant = f"{summary['backend']}_{summary['constraint']}_{summary['prompt_encoding']}_{summary['injection']}"
        source = "host" if summary["backend"] == "qat" else "host-int"
        for metric in ("answer_correct_rows", "syntax_valid_rows", "rows_with_repeated_calc_close", "ended_rows",
                       "dead_end_steps"):
            rows.append(["E048", variant, metric, "rows_of_133" if metric != "dead_end_steps" else "steps",
                         summary[metric], source, 1, summary[metric], summary[metric], summary[metric], 0, commit,
                         timestamp])
        lines.append(f"| {summary['backend']} | {summary['constraint']} | {summary['prompt_encoding']} | "
                     f"{summary['injection']} | {summary['answer_correct_rows']} | {summary['syntax_valid_rows']} | "
                     f"{summary['rows_with_repeated_calc_close']} | {summary['ended_rows']} | "
                     f"{summary['dead_end_steps']} |")

    comparisons = []
    for backend in ("int8", "qat"):
        comparisons += [
            (f"{backend}_{mode}_whole_strip929", f"{backend}_none_whole_strip929")
            for mode in ("numbers", "grammar", "grammar_once")
        ]
        comparisons += [
            (f"{backend}_grammar_whole_strip929", f"{backend}_numbers_whole_strip929"),
            (f"{backend}_grammar_once_whole_strip929", f"{backend}_grammar_whole_strip929"),
            (f"{backend}_none_segments_strip929", f"{backend}_none_whole_strip929"),
            (f"{backend}_grammar_segments_strip929", f"{backend}_grammar_whole_strip929"),
            (f"{backend}_grammar_whole_keep929", f"{backend}_grammar_whole_strip929"),
        ]
    comparisons.append(("int8_numbers_whole_keep929", "int8_none_whole_strip929"))
    comparisons.append(("packed32_numbers_whole_keep929", "int8_numbers_whole_keep929"))
    lines += ["", "## Paired comparisons (b = wrong to right, c = right to wrong; keep needs b - c >= 5 and p < 0.1)", "",
              "| Candidate | Incumbent | b | c | b - c | one-sided p | Passes |", "|---|---|---:|---:|---:|---:|---|"]
    for candidate_name, incumbent_name in comparisons:
        candidate, incumbent = load_run(candidate_name), load_run(incumbent_name)
        if candidate is None or incumbent is None:
            continue
        gate = paired(candidate, incumbent)
        lines.append(f"| {candidate_name} | {incumbent_name} | {gate['b']} | {gate['c']} | {gate['net']} | "
                     f"{gate['p']:.4g} | {'yes' if gate['passes'] else 'no'} |")
        source = "host" if candidate_name.startswith("qat") else "host-int"
        rows.append(["E048", f"{candidate_name}__vs__{incumbent_name}", "paired_net_gain", "rows", gate["net"],
                     source, 1, gate["net"], gate["net"], gate["net"], 0, commit, timestamp])

    coverage = gold_expression_coverage(arguments.assets_root)
    coverage_sentence = (f"{coverage['gold_spans']} gold `<calc>` spans in {coverage['training_rows']} training rows "
                         f"({coverage['selection_rows_excluded']} selection rows excluded).")
    lines += ["", "## Constraint coverage of gold training expressions `[host-int]`", "",
              coverage_sentence, "",
              "| Mode | Accepted | Share | First rejected examples |", "|---|---:|---:|---|"]
    for mode, count in coverage["accepted"].items():
        share = count / coverage["gold_spans"]
        lines.append(f"| {mode} | {count} | {share:.4f} | {', '.join(coverage['rejected_examples'][mode]) or 'none'} |")
        rows.append(["E048", f"coverage_{mode}", "gold_spans_accepted", "spans", count, "host-int", 1, count, count,
                     count, 0, commit, timestamp])

    with (EXPERIMENT_DIRECTORY / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
                         "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"])
        writer.writerows(rows)
    (EXPERIMENT_DIRECTORY / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
