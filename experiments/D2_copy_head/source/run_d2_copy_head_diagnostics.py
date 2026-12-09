"""Run D1 (copy-index linear probes) and D2 (F66 weight-only scorer, O14 attention on F65 probes) on the shipped student [host].

Read-only: the checkpoint is loaded under no_grad and never written. Development probes only; the F51 probe rows, the
133 selection rows and the 150-row eval are never read. Outputs go to experiments/D2_copy_head/.

Run from the repository root:
    PYTHONPATH=. .venv/bin/python experiments/D2_copy_head/source/run_d2_copy_head_diagnostics.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sentencepiece as spm

from tools.ffn_observatory.research.attention_view import attention_view_for_digit_queries
from tools.ffn_observatory.research.copy_alignment import align_expression_digits
from tools.ffn_observatory.research.copy_head_scorer import score_copy_heads
from tools.ffn_observatory.research.d1_copy_probe import D1_VERSION, collect_d1_dataset, run_d1_probe_plan
from tools.ffn_observatory.research.single_digit_probes import (
    enumerate_single_digit_probe_pairs,
    write_probe_pairs_jsonl,
)
from tools.ffn_observatory.research.student_attention_capture import run_student_once_and_capture
from tools.ffn_observatory.research.student_copy_weights import compose_copy_weights_for_scorer, load_student_read_only
from tools.ffn_observatory.research.student_probe_tokens import (
    encode_probe_side,
    expression_digit_queries,
    run_level_source_key_sets,
)
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/D2_copy_head"
CONFIGURATION_PATH = EXPERIMENT_DIRECTORY / "configuration.json"
PROBE_FILE_PATH = EXPERIMENT_DIRECTORY / "probes/f65_single_digit_pairs_development.jsonl"
RESULTS_CSV_PATH = EXPERIMENT_DIRECTORY / "results.csv"
RESULTS_D1_JSON_PATH = EXPERIMENT_DIRECTORY / "results_d1_probe.json"
RESULTS_D2_JSON_PATH = EXPERIMENT_DIRECTORY / "results_d2_copy_head.json"
MEASUREMENT_LABEL = "[host]"


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def current_git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True, text=True,
                               check=True)
    return completed.stdout.strip()


def build_development_probe_records(base_expressions: list[str], phrasing_index: int) -> list[dict]:
    """Accepted F65 single-digit pairs over the listed base expressions. Rejected candidates are only counted."""
    records: list[dict] = []
    for base_expression in base_expressions:
        for result in enumerate_single_digit_probe_pairs(base_expression, phrasing_index=phrasing_index):
            if result.record is not None:
                records.append(result.record)
    if not records:
        raise ValueError("no accepted single-digit probe pairs were produced")
    return records


def score_o14_attention_on_probe_sides(model, processor, records: list[dict], attention_layer_index: int) -> dict:
    """O14 per head, pooled over every scored digit query of both sides of every record."""
    pointer_hits = 0
    scored_queries = 0
    source_mass_total = 0.0
    queries_without_sources = 0
    sides_without_any_source = 0
    for record in records:
        for side_name in ("base", "variant"):
            side = record[side_name]
            layout = encode_probe_side(user_text=side["user_text"], bot_text=side["reply_text"], processor=processor)
            alignment = align_expression_digits(expression=layout.expression, prompt_text=side["user_text"])
            queries = expression_digit_queries(layout)
            key_sets = run_level_source_key_sets(layout, alignment, queries)
            queries_without_sources += sum(1 for key_set in key_sets.values() if not key_set)
            if not any(key_sets.values()):
                sides_without_any_source += 1
                continue
            _, probabilities = run_student_once_and_capture(model, list(layout.token_ids), attention_layer_index)
            view = attention_view_for_digit_queries(probabilities, key_sets)
            for entry in view.per_head_per_query[0].values():
                scored_queries += 1
                pointer_hits += int(entry.pointer_hit)
                source_mass_total += entry.source_attention_mass
    if scored_queries == 0:
        raise ValueError("O14 scored no queries; nothing to report")
    return {
        "head_count": 1,
        "scored_queries": scored_queries,
        "pointer_hits": pointer_hits,
        "pointer_hit_rate": pointer_hits / scored_queries,
        "mean_source_attention_mass": source_mass_total / scored_queries,
        "queries_without_sources": queries_without_sources,
        "sides_without_any_source": sides_without_any_source,
        "measurement_label": MEASUREMENT_LABEL,
    }


def d1_verdict_for_layer(layer_result: dict) -> str:
    margin = layer_result["margin_over_control_mean"]
    if margin > 0.30:
        return "strong"
    if margin >= 0.05:
        return "weakly_readable"
    return "not_readable"


def write_results_csv(rows: list[dict]) -> None:
    columns = ["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
               "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc", "note"]
    with RESULTS_CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def main() -> None:
    configuration = json.loads(CONFIGURATION_PATH.read_text(encoding="utf-8"))
    checkpoint_path = REPOSITORY_ROOT / configuration["checkpoint"]
    config_path = REPOSITORY_ROOT / configuration["model_config"]
    attention_layer_index = int(configuration["attention_layer_index"])
    commit = current_git_commit()
    timestamp = datetime.now(UTC).isoformat()

    records = build_development_probe_records(configuration["base_expressions"], int(configuration["phrasing_index"]))
    PROBE_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_probe_pairs_jsonl(records, PROBE_FILE_PATH)

    model = load_student_read_only(checkpoint_path, config_path)
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    checkpoint_sha256 = sha256_of_file(checkpoint_path)

    # F66: weight-only copy-head scorer. Single head, so the ranking is trivial; the scores are what matter.
    composed = compose_copy_weights_for_scorer(model, attention_layer_index)
    f66_report = score_copy_heads(embedding=composed["embedding"], unembedding=composed["unembedding"],
                                  ov_matrices=composed["ov_matrices"])
    f66_head_scores = [asdict(score) for score in f66_report.head_scores]
    f66_strong_heads = [score["head"] for score in f66_head_scores
                        if score["self_argmax_rate"] >= configuration["thresholds"]["f66_strong_copy_head_self_argmax_rate"]]

    # O14: attention on F65 probe sides.
    o14 = score_o14_attention_on_probe_sides(model, processor, records, attention_layer_index)
    o14_strong = (o14["pointer_hit_rate"] >= configuration["thresholds"]["o14_strong_copy_head_pointer_hit_rate"]
                  and o14["scored_queries"] >= configuration["thresholds"]["o14_minimum_scored_queries"])

    # D1: linear probes per residual layer, with shuffled-label control, over the same probe records.
    dataset = collect_d1_dataset(model, records=records, processor=processor, attention_layer_index=attention_layer_index)
    d1_results = run_d1_probe_plan(dataset, seed=int(configuration["d1_seed"]), repeats=int(configuration["d1_repeats"]))
    for layer_key, layer_result in d1_results.items():
        for label_name, label_result in layer_result.items():
            label_result["verdict"] = d1_verdict_for_layer(
                {"margin_over_control_mean": label_result["margin_over_control_mean"]})

    d1_document = {
        "version": D1_VERSION,
        "measurement_label": MEASUREMENT_LABEL,
        "checkpoint_sha256": checkpoint_sha256,
        "probe_file": PROBE_FILE_PATH.name,
        "probe_file_sha256": sha256_of_file(PROBE_FILE_PATH),
        "seed": int(configuration["d1_seed"]),
        "repeats": int(configuration["d1_repeats"]),
        "attention_layer_index": attention_layer_index,
        "row_count": len(dataset["template_families"]),
        "family_count": len(np.unique(dataset["template_families"])),
        "results": d1_results,
    }
    RESULTS_D1_JSON_PATH.write_text(json.dumps(d1_document, indent=2, sort_keys=True), encoding="utf-8")

    d2_document = {
        "measurement_label": MEASUREMENT_LABEL,
        "checkpoint_sha256": checkpoint_sha256,
        "probe_records": len(records),
        "f66": {
            "version": f66_report.version,
            "head_scores": f66_head_scores,
            "ranking": list(f66_report.ranking),
            "strong_heads": f66_strong_heads,
            "positional_status": f66_report.positional_status,
            "excluded_terms": list(composed["excluded_terms"]),
        },
        "o14": o14,
        "o14_strong_head_present": bool(o14_strong),
        "any_strong_copy_head": bool(f66_strong_heads) or bool(o14_strong),
    }
    RESULTS_D2_JSON_PATH.write_text(json.dumps(d2_document, indent=2, sort_keys=True), encoding="utf-8")

    rows: list[dict] = []
    for head_score in f66_head_scores:
        head = head_score["head"]
        rows.append({"experiment_id": "D2", "variant_name": f"F66_head_{head}", "metric_name": "self_argmax_rate",
                     "metric_unit": "fraction", "value": head_score["self_argmax_rate"], "measurement_source": "host",
                     "repetitions": 1, "git_commit": commit, "timestamp_utc": timestamp,
                     "note": "weight-only; single head; no positional score"})
        rows.append({"experiment_id": "D2", "variant_name": f"F66_head_{head}", "metric_name": "diagonal_mean",
                     "metric_unit": "logit", "value": head_score["diagonal_mean"], "measurement_source": "host",
                     "repetitions": 1, "git_commit": commit, "timestamp_utc": timestamp, "note": ""})
    rows.append({"experiment_id": "D2", "variant_name": "O14_head_0", "metric_name": "pointer_hit_rate",
                 "metric_unit": "fraction", "value": o14["pointer_hit_rate"], "measurement_source": "host",
                 "repetitions": o14["scored_queries"], "git_commit": commit, "timestamp_utc": timestamp,
                 "note": f"scored_queries={o14['scored_queries']}; queries_without_sources={o14['queries_without_sources']}"})
    rows.append({"experiment_id": "D2", "variant_name": "O14_head_0", "metric_name": "mean_source_attention_mass",
                 "metric_unit": "fraction", "value": o14["mean_source_attention_mass"], "measurement_source": "host",
                 "repetitions": o14["scored_queries"], "git_commit": commit, "timestamp_utc": timestamp, "note": ""})
    for layer_key, layer_result in d1_results.items():
        for label_name, label_result in layer_result.items():
            per_seed_margins = [seed["held_out_accuracy"] - seed["shuffled_label_control_accuracy"]
                                for seed in label_result["per_seed"]]
            margins = np.array(per_seed_margins)
            variant = f"D1_{layer_key}_{label_name}"
            common = {"experiment_id": "D2", "variant_name": variant, "measurement_source": "host",
                      "repetitions": len(margins), "git_commit": commit, "timestamp_utc": timestamp}
            rows.append({**common, "metric_name": "margin_over_control_mean", "metric_unit": "accuracy",
                         "value": label_result["margin_over_control_mean"], "median": float(np.median(margins)),
                         "min": float(margins.min()), "max": float(margins.max()),
                         "iqr": float(np.percentile(margins, 75) - np.percentile(margins, 25)),
                         "note": f"verdict={label_result['verdict']}"})
            rows.append({**common, "metric_name": "held_out_accuracy_mean", "metric_unit": "accuracy",
                         "value": label_result["held_out_accuracy_mean"], "note": ""})
            rows.append({**common, "metric_name": "shuffled_label_control_mean", "metric_unit": "accuracy",
                         "value": label_result["shuffled_label_control_mean"],
                         "note": f"chance={label_result['chance_accuracy']:.4f}"})
            rows.append({**common, "metric_name": "held_out_majority_class_rate_mean", "metric_unit": "accuracy",
                         "value": label_result["majority_class_rate_mean"], "note": ""})
    write_results_csv(rows)
    print(json.dumps({"o14": o14, "f66_strong_heads": f66_strong_heads,
                      "o14_strong": bool(o14_strong), "rows_written": len(rows)}, indent=2))
    for layer_key, layer_result in d1_results.items():
        for label_name, label_result in layer_result.items():
            print(layer_key, label_name, round(label_result["margin_over_control_mean"], 4),
                  label_result["verdict"], round(label_result["held_out_accuracy_mean"], 4),
                  round(label_result["shuffled_label_control_mean"], 4))


if __name__ == "__main__":
    main()
