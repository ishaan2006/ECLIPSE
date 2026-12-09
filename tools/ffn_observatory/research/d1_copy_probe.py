"""D1 logistic probe for copy features: which prompt number is copied, and which digit index [host].

Written for D1 and not run. Question: is the copy index readable from the residual stream before each layer?

Targets, one row per expression digit that is copied from a prompt digit run (status `copied` in F63):
- prompt number index: which prompt digit run the expression run copies (0-based, in prompt order);
- digit index: which digit inside the expression run (0-based, from the left).

Features: the residual-stream input to a layer, at the query position (the digit's token position minus one).
Template family: the base expression of each F65 pair, so whole families are held out together.
Probe: `linear_probe.run_linear_probe_with_controls`, which has held-out families, regularization chosen on development
families only, and a shuffled-label control with the same regularization.

Inputs are accepted F65 pair records (one JSON object per line), read-only. The output path is refused if it is under
an eval path. Probe data is development data only; it must never be used for selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm

from tools.ffn_observatory.research.copy_alignment import STATUS_ALIGNED, STATUS_COPIED, align_expression_digits
from tools.ffn_observatory.research.linear_probe import run_linear_probe_with_controls
from tools.ffn_observatory.research.student_attention_capture import run_student_once_and_capture
from tools.ffn_observatory.research.student_copy_weights import load_student_read_only
from tools.ffn_observatory.research.student_probe_tokens import (
    encode_probe_side,
    expression_digit_queries,
)
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH

D1_VERSION = "d1-copy-probe-v2"
D1_DEFAULT_REPEATS = 10
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "train/configs/stage3_final.json"
DEFAULT_ATTENTION_LAYER_INDEX = 3


@dataclass(frozen=True)
class D1Row:
    probe_family: str
    side: str
    query_position: int
    prompt_number_index: int
    digit_index: int
    expression_run_index: int


def check_not_eval_path(path: str | Path) -> Path:
    """Raise ValueError if the path is under an eval directory or has 'eval' in its file name."""
    resolved = Path(path)
    if any(part.lower() == "eval" for part in resolved.parts[:-1]) or "eval" in resolved.stem.lower():
        raise ValueError(f"refusing to use an eval path for D1 probe data: {resolved}")
    return resolved


def copy_labels_from_alignment(alignment) -> list[tuple[int, int, int]]:
    """(expression run index, digit index in run, source prompt run index) for every digit of every copied run.

    Ambiguous, constant, derived and absent runs are not labelled: D1 needs one unambiguous source.
    """
    if alignment.status != STATUS_ALIGNED:
        raise ValueError(f"alignment status is {alignment.status!r}; D1 needs an approved probe template")
    labels: list[tuple[int, int, int]] = []
    for digit_alignment in alignment.digits:
        if digit_alignment.status != STATUS_COPIED:
            continue
        source_index = digit_alignment.source_prompt_literal_index
        labels.append((digit_alignment.expression_literal_index, digit_alignment.expression_digit_index, source_index))
    return labels


def d1_rows_for_side(*, family: str, side: str, user_text: str, bot_text: str, processor: spm.SentencePieceProcessor):
    """Token layout of one probe side, and one D1Row per copied expression digit."""
    layout = encode_probe_side(user_text=user_text, bot_text=bot_text, processor=processor)
    alignment = align_expression_digits(expression=layout.expression, prompt_text=user_text)
    query_by_run_and_digit = {
        (query.expression_run_index, query.digit_index_within_run): query
        for query in expression_digit_queries(layout)
    }
    rows = []
    for run_index, digit_index, source_index in copy_labels_from_alignment(alignment):
        query = query_by_run_and_digit[(run_index, digit_index)]
        rows.append(
            D1Row(
                probe_family=family,
                side=side,
                query_position=query.query_position,
                prompt_number_index=source_index,
                digit_index=digit_index,
                expression_run_index=run_index,
            )
        )
    return layout, rows


def collect_d1_dataset(model, *, records: list[dict], processor: spm.SentencePieceProcessor,
                       attention_layer_index: int = DEFAULT_ATTENTION_LAYER_INDEX) -> dict:
    """Residual features per layer and both labels, for the base and variant side of every F65 pair record."""
    features_by_layer: list[list[np.ndarray]] = [[] for _ in model.sequence_mixers]
    prompt_number_labels: list[int] = []
    digit_index_labels: list[int] = []
    families: list[str] = []
    for record in records:
        family = str(record["base"]["expression"])
        for side_name in ("base", "variant"):
            side = record[side_name]
            layout, rows = d1_rows_for_side(family=family, side=side_name, user_text=side["user_text"],
                                            bot_text=side["reply_text"], processor=processor)
            if not rows:
                continue
            residual_inputs, _ = run_student_once_and_capture(model, list(layout.token_ids), attention_layer_index)
            for row in rows:
                for layer_index, residual in enumerate(residual_inputs):
                    features_by_layer[layer_index].append(residual[row.query_position])
                prompt_number_labels.append(row.prompt_number_index)
                digit_index_labels.append(row.digit_index)
                families.append(row.probe_family)
    if not families:
        raise ValueError("no copied expression digits in the records; D1 has nothing to probe")
    return {
        "features_by_layer": [np.stack(layer_features) for layer_features in features_by_layer],
        "prompt_number_labels": np.array(prompt_number_labels, dtype=np.int64),
        "digit_index_labels": np.array(digit_index_labels, dtype=np.int64),
        "template_families": np.array(families),
    }


def _summarize_repeats(per_seed_results: list[dict]) -> dict:
    """Mean and spread over seeds. Each seed picks its own held-out families and its own shuffle, so one seed is noisy."""
    real = np.array([result["held_out_accuracy"] for result in per_seed_results])
    control = np.array([result["shuffled_label_control_accuracy"] for result in per_seed_results])
    return {
        "repeats": len(per_seed_results),
        "held_out_accuracy_mean": float(real.mean()),
        "held_out_accuracy_sd": float(real.std(ddof=1)) if len(real) > 1 else 0.0,
        "shuffled_label_control_mean": float(control.mean()),
        "shuffled_label_control_sd": float(control.std(ddof=1)) if len(control) > 1 else 0.0,
        "margin_over_control_mean": float((real - control).mean()),
        "chance_accuracy": per_seed_results[0]["chance_accuracy"],
        "majority_class_rate_mean": float(np.mean([result["held_out_majority_class_rate"] for result in per_seed_results])),
        "per_seed": per_seed_results,
        "measurement_label": "[host]",
    }


def run_d1_probe_plan(dataset: dict, *, seed: int, repeats: int = D1_DEFAULT_REPEATS) -> dict:
    """Probe each layer for both labels over `repeats` consecutive seeds, starting at `seed`.

    The decision uses margin_over_control_mean (real minus shuffled-label control). Every seed carries its own control.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    results: dict[str, dict] = {}
    for layer_index, features in enumerate(dataset["features_by_layer"]):
        layer_result: dict[str, dict] = {}
        for label_name, labels in (
            ("prompt_number_index", dataset["prompt_number_labels"]),
            ("digit_index", dataset["digit_index_labels"]),
        ):
            per_seed = [
                run_linear_probe_with_controls(features, labels, dataset["template_families"], seed=seed + offset)
                for offset in range(repeats)
            ]
            layer_result[label_name] = _summarize_repeats(per_seed)
        results[f"layer_{layer_index}"] = layer_result
    return results


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="D1 copy-index linear probe (written, not run by the build).")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--probes", required=True, type=Path, help="F65 pair records, one JSON object per line")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--attention-layer-index", type=int, default=DEFAULT_ATTENTION_LAYER_INDEX)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--repeats", type=int, default=D1_DEFAULT_REPEATS)
    arguments = parser.parse_args(argv)

    check_not_eval_path(arguments.probes)
    check_not_eval_path(arguments.output)
    records = [json.loads(line) for line in arguments.probes.read_text(encoding="utf-8").splitlines() if line.strip()]
    model = load_student_read_only(arguments.checkpoint, arguments.config)
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    dataset = collect_d1_dataset(model, records=records, processor=processor,
                                 attention_layer_index=arguments.attention_layer_index)
    results = run_d1_probe_plan(dataset, seed=arguments.seed, repeats=arguments.repeats)
    document = {
        "version": D1_VERSION,
        "measurement_label": "[host]",
        "checkpoint_sha256": _sha256_of_file(arguments.checkpoint),
        "probe_file": arguments.probes.name,
        "seed": arguments.seed,
        "repeats": arguments.repeats,
        "attention_layer_index": arguments.attention_layer_index,
        "row_count": len(dataset["template_families"]),
        "family_count": len(np.unique(dataset["template_families"])),
        "results": results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
