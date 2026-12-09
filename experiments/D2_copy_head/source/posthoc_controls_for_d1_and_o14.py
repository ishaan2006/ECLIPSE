"""POST-HOC controls for the D1 and O14 results [host]. Not pre-registered; does not change any pre-registered verdict.

Why these controls exist: the D1 copy-index label is the prompt number a digit copies. In these probes that is almost
always set by which operator precedes the digit (first run copies prompt number 0, second run copies number 1). A probe
that only reads the token before the digit could therefore score well without any copy mechanism. The shuffled-label
control does not catch this, because it breaks the label-to-feature link but keeps the structure of the rows.

Controls:
1. D1 token-identity baseline: the same D1 rows, same probe plan, same seeds, but the feature is the one-hot identity of
   the token at the query position (1024 columns). No residual stream, no attention.
2. O14 chance rate: the pointer-hit rate that a uniform attention distribution over the causal prefix would give on the
   same scored queries, expected hit = |source keys| / (query position + 1), averaged over scored queries.

Run from the repository root:
    PYTHONPATH=. .venv/bin/python experiments/D2_copy_head/source/posthoc_controls_for_d1_and_o14.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sentencepiece as spm

from experiments.D2_copy_head.source.run_d2_copy_head_diagnostics import (
    CONFIGURATION_PATH,
    EXPERIMENT_DIRECTORY,
    PROBE_FILE_PATH,
    REPOSITORY_ROOT,
)
from tools.ffn_observatory.research.copy_alignment import align_expression_digits
from tools.ffn_observatory.research.d1_copy_probe import d1_rows_for_side, run_d1_probe_plan
from tools.ffn_observatory.research.student_attention_capture import run_student_once_and_capture
from tools.ffn_observatory.research.student_copy_weights import load_student_read_only
from tools.ffn_observatory.research.student_probe_tokens import (
    encode_probe_side,
    expression_digit_queries,
    run_level_source_key_sets,
)
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH

POSTHOC_RESULTS_PATH = EXPERIMENT_DIRECTORY / "results_posthoc_controls.json"
VOCABULARY_SIZE = 1024


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_token_identity_dataset(records: list[dict], processor: spm.SentencePieceProcessor) -> dict:
    """Same rows as D1: one-hot of the token at the query position, with the same labels and families."""
    features: list[np.ndarray] = []
    prompt_number_labels: list[int] = []
    digit_index_labels: list[int] = []
    families: list[str] = []
    for record in records:
        family = str(record["base"]["expression"])
        for side_name in ("base", "variant"):
            side = record[side_name]
            layout, rows = d1_rows_for_side(family=family, side=side_name, user_text=side["user_text"],
                                            bot_text=side["reply_text"], processor=processor)
            for row in rows:
                one_hot = np.zeros(VOCABULARY_SIZE)
                one_hot[layout.token_ids[row.query_position]] = 1.0
                features.append(one_hot)
                prompt_number_labels.append(row.prompt_number_index)
                digit_index_labels.append(row.digit_index)
                families.append(row.probe_family)
    return {
        "features_by_layer": [np.stack(features)],
        "prompt_number_labels": np.array(prompt_number_labels, dtype=np.int64),
        "digit_index_labels": np.array(digit_index_labels, dtype=np.int64),
        "template_families": np.array(families),
    }


def uniform_attention_pointer_chance(records: list[dict], processor: spm.SentencePieceProcessor) -> dict:
    """Expected pointer-hit rate under uniform attention over the causal prefix, on the same scored queries as O14."""
    expected_hits = []
    for record in records:
        for side_name in ("base", "variant"):
            side = record[side_name]
            layout = encode_probe_side(user_text=side["user_text"], bot_text=side["reply_text"], processor=processor)
            alignment = align_expression_digits(expression=layout.expression, prompt_text=side["user_text"])
            queries = expression_digit_queries(layout)
            key_sets = run_level_source_key_sets(layout, alignment, queries)
            for query in queries:
                source_keys = key_sets[query.query_position]
                if not source_keys:
                    continue
                causal_prefix_length = query.query_position + 1
                expected_hits.append(len(source_keys & set(range(causal_prefix_length))) / causal_prefix_length)
    return {
        "scored_queries": len(expected_hits),
        "uniform_attention_expected_pointer_hit_rate": float(np.mean(expected_hits)),
        "measurement_label": "[host]",
    }


def any_prompt_digit_pointer_rate(records: list[dict], processor: spm.SentencePieceProcessor,
                                  model, attention_layer_index: int) -> dict:
    """O14 rule with a looser source set: argmax lands on ANY prompt digit token, not the copied number's tokens.

    If this rate is close to the O14 rate, the head may only be attending to digits in general, not to the right number.
    """
    hits = 0
    scored = 0
    right_number_given_digit_hit = 0
    chance_right_number_given_digit = []
    for record in records:
        for side_name in ("base", "variant"):
            side = record[side_name]
            layout = encode_probe_side(user_text=side["user_text"], bot_text=side["reply_text"], processor=processor)
            alignment = align_expression_digits(expression=layout.expression, prompt_text=side["user_text"])
            queries = expression_digit_queries(layout)
            key_sets = run_level_source_key_sets(layout, alignment, queries)
            scored_queries = [query for query in queries if key_sets[query.query_position]]
            if not scored_queries:
                continue
            prompt_digit_positions = {position for run in layout.prompt_runs for position in run.token_positions}
            _, probabilities = run_student_once_and_capture(model, list(layout.token_ids), attention_layer_index)
            for query in scored_queries:
                argmax_key = int(np.argmax(probabilities[0, query.query_position]))
                source_keys = key_sets[query.query_position]
                hits += int(argmax_key in prompt_digit_positions)
                right_number_given_digit_hit += int(argmax_key in source_keys and argmax_key in prompt_digit_positions)
                chance_right_number_given_digit.append(len(source_keys) / len(prompt_digit_positions))
                scored += 1
    return {
        "scored_queries": scored,
        "any_prompt_digit_pointer_hit_rate": hits / scored,
        "right_number_rate_given_digit_hit": right_number_given_digit_hit / hits,
        "uniform_over_prompt_digits_expected_right_number_given_digit": float(np.mean(chance_right_number_given_digit)),
        "measurement_label": "[host]",
    }


def main() -> None:
    configuration = json.loads(CONFIGURATION_PATH.read_text(encoding="utf-8"))
    records = load_records(PROBE_FILE_PATH)
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))

    token_dataset = collect_token_identity_dataset(records, processor)
    token_plan = run_d1_probe_plan(token_dataset, seed=int(configuration["d1_seed"]),
                                   repeats=int(configuration["d1_repeats"]))
    chance = uniform_attention_pointer_chance(records, processor)
    model = load_student_read_only(REPOSITORY_ROOT / configuration["checkpoint"], REPOSITORY_ROOT / configuration["model_config"])
    any_digit = any_prompt_digit_pointer_rate(records, processor, model, int(configuration["attention_layer_index"]))
    document = {
        "status": "post-hoc, not pre-registered",
        "measurement_label": "[host]",
        "token_identity_d1_baseline": {
            "row_count": len(token_dataset["template_families"]),
            "results": token_plan,
        },
        "o14_uniform_attention_chance": chance,
        "o14_any_prompt_digit_control": any_digit,
    }
    POSTHOC_RESULTS_PATH.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    for layer_result in token_plan.values():
        for label_name, label_result in layer_result.items():
            print("token-identity", label_name, "held_out", round(label_result["held_out_accuracy_mean"], 4),
                  "control", round(label_result["shuffled_label_control_mean"], 4),
                  "margin", round(label_result["margin_over_control_mean"], 4))
    print("o14 uniform chance", round(chance["uniform_attention_expected_pointer_hit_rate"], 4),
          "over", chance["scored_queries"], "queries")


if __name__ == "__main__":
    main()
