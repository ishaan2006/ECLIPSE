"""Shared F11 fixtures and the independent database read path.

The synthetic run is a tiny Stage3-shaped model collected through the real ``python -m tools.ffn_observatory collect``
entry point, so the run exercises the same collect, persist and manifest code as a production run. The truth values
used by the agreement and browser tests come from a plain ``sqlite3`` connection and ``json`` reads of the saved files.
They never call the server, the storage module, or the viewer code.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import torch

from tools.ffn_observatory.__main__ import main
from train.stage3_model import Stage3Config, Stage3LanguageModel

# Seed 6 with four routed experts and top-1 routing leaves routed:2 with zero opportunities (an unobserved bank),
# while the other routed banks and the anchor are observed. Found by scanning seeds 0-13 with the CLI (see F11 spec).
FIXTURE_SEED = 6
FIXTURE_EXPERT_COUNT = 4
FIXTURE_TOP_K = 1
UNOBSERVED_BANK_IDENTIFIER = "layer:0/routed:2"
OBSERVED_BANK_IDENTIFIER = "layer:0/routed:0"
ANCHOR_BANK_IDENTIFIER = "layer:0/anchor"
FIXTURE_RUN_DIRECTORY_NAME = "f11-stage3-fixture"

# The SQLite file name is written by the storage layer. It is spelled out here so the truth reader stays independent.
DATABASE_FILE = "stats.sqlite"
MANIFEST_FILE = "manifest.json"

COUNT_FIELDS = (
    "finite_count", "nonfinite_count", "activation_count", "positive_count", "negative_count", "zero_count",
    "selected_count", "pre_mask_nonzero_count", "masked_nonzero_count", "quantization_zero_count",
    "saturation_count", "boundary_count",
)
MOMENT_FIELDS = ("sum_abs", "active_sum", "active_abs_sum", "mean", "m2", "minimum", "maximum")


def build_stage3_fixture_run(parent_directory: Path) -> Path:
    """Collect the synthetic fixture into ``parent_directory/FIXTURE_RUN_DIRECTORY_NAME`` via the CLI."""
    parent_directory.mkdir(parents=True, exist_ok=True)
    config = Stage3Config(
        vocab_size=16, width=8, num_layers=1, layer_types=("mingru",), kv_dim=4, expert_hidden=8,
        expert_count=FIXTURE_EXPERT_COUNT, top_k_mask=FIXTURE_TOP_K, shared_anchor_units=2,
        class_factored_head=False, qat=True, max_seq_len=8,
    )
    config_path = parent_directory / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    torch.manual_seed(FIXTURE_SEED)
    checkpoint = parent_directory / "weights.pt"
    torch.save(Stage3LanguageModel(config).eval().state_dict(), checkpoint)
    input_path = parent_directory / "input.jsonl"
    rows = [
        {"sample_id": "a", "token_ids": [1, 2, 3, 4, 5, 6, 7]},
        {"sample_id": "b", "token_ids": [4, 5, 9, 10]},
        {"sample_id": "c", "token_ids": [6, 7, 8, 2, 3]},
    ]
    input_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    provenance_path = parent_directory / "provenance.json"
    provenance_path.write_text(json.dumps({"external_token_ids": True, "vocabulary_provenance": "synthetic F11 fixture"}),
                               encoding="utf-8")
    output = parent_directory / FIXTURE_RUN_DIRECTORY_NAME
    exit_status = main([
        "collect", "--adapter", "stage3-sequence", "--config", str(config_path), "--checkpoint", str(checkpoint),
        "--input", str(input_path), "--input-provenance", str(provenance_path), "--output", str(output),
        "--batch-size", "2",
    ])
    if exit_status != 0:
        raise RuntimeError(f"fixture collection through the CLI failed with exit status {exit_status}")
    return output


def read_truth_from_database(run_directory: Path) -> dict:
    """Independent read of a saved run: plain sqlite3 plus json, no observatory code.

    Rates are recomputed here from the stored counts and denominators. A zero denominator gives None, not 0.
    """
    manifest = json.loads((run_directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    connection = sqlite3.connect(f"file:{(run_directory / DATABASE_FILE).resolve()}?mode=ro", uri=True)
    try:
        layer_opportunities = dict(connection.execute("SELECT layer_index, opportunities FROM layer_stats"))
        banks = {}
        for bank_id, layer, kind, expert, width, opportunities, capabilities in connection.execute(
            "SELECT bank_identifier, layer_index, bank_kind, expert_index, neuron_count, bank_opportunities,"
            " stage_capabilities_json FROM banks ORDER BY bank_identifier"
        ):
            neuron_columns = ", ".join(COUNT_FIELDS + MOMENT_FIELDS)
            neurons = {}
            for row in connection.execute(
                f"SELECT neuron_index, {neuron_columns} FROM neuron_stats WHERE bank_identifier = ? ORDER BY neuron_index",
                (bank_id,),
            ):
                values = dict(zip(COUNT_FIELDS + MOMENT_FIELDS, row[1:], strict=True))
                for name, value in values.items():
                    if isinstance(value, float) and math.isnan(value):
                        raise ValueError(f"{bank_id} neuron {row[0]} {name} is NaN; NULL is the unobserved encoding")
                activation = values["activation_count"]
                global_denominator = layer_opportunities[layer]
                neurons[row[0]] = {
                    **values,
                    "conditional_rate": None if not opportunities else activation / opportunities,
                    "global_rate": None if not global_denominator else activation / global_denominator,
                }
            banks[bank_id] = {
                "layer_index": layer,
                "bank_kind": kind,
                "expert_index": expert,
                "neuron_count": width,
                "bank_opportunities": opportunities,
                "layer_opportunities": layer_opportunities[layer],
                "stage_capabilities": None if capabilities is None else json.loads(capabilities),
                "neurons": neurons,
            }
        status = connection.execute("SELECT status FROM runs").fetchone()[0]
    finally:
        connection.close()
    return {"run_id": manifest["run_id"], "status": status, "result_label": manifest["result_label"],
            "layer_opportunities": layer_opportunities, "banks": banks}


def _same_number(api_value, truth_value) -> bool:
    if api_value is None or truth_value is None:
        return api_value is None and truth_value is None
    return math.isclose(float(api_value), float(truth_value), rel_tol=1e-9, abs_tol=1e-12)


def compare_api_bank_to_truth(api_bank: dict, truth_bank: dict) -> list[str]:
    """Return human-readable mismatches. Empty means the API agrees with the database for every field.

    Null (NULL in the database, null in JSON) must match null exactly. A null on one side and a real 0 on the other
    is reported as a mismatch, never tolerated.
    """
    problems = []
    if api_bank["bank_opportunities"] != str(truth_bank["bank_opportunities"]):
        problems.append(f"bank_opportunities api={api_bank['bank_opportunities']!r} db={truth_bank['bank_opportunities']}")
    if api_bank["layer_opportunities"] != str(truth_bank["layer_opportunities"]):
        problems.append(f"layer_opportunities api={api_bank['layer_opportunities']!r} db={truth_bank['layer_opportunities']}")
    api_neurons = {neuron["neuron_index"]: neuron for neuron in api_bank["neurons"]}
    if sorted(api_neurons) != sorted(truth_bank["neurons"]):
        problems.append("neuron index sets differ")
        return problems
    for index, truth in truth_bank["neurons"].items():
        api = api_neurons[index]
        for name in COUNT_FIELDS:
            api_text, truth_text = api[name], truth[name]
            if truth_text is None:
                if api_text is not None:
                    problems.append(f"neuron {index} {name}: db NULL but api {api_text!r}")
            elif api_text != str(truth_text):
                problems.append(f"neuron {index} {name}: api {api_text!r} != db {truth_text}")
        for name in MOMENT_FIELDS:
            if not _same_number(api[name], truth[name]):
                problems.append(f"neuron {index} {name}: api {api[name]!r} != db {truth[name]!r}")
        for name in ("conditional_rate", "global_rate"):
            if not _same_number(api[name], truth[name]):
                problems.append(f"neuron {index} {name}: api {api[name]!r} != db {truth[name]!r}")
    return problems


def assert_api_bank_agrees_with_truth(api_bank: dict, truth_bank: dict) -> None:
    problems = compare_api_bank_to_truth(api_bank, truth_bank)
    if problems:
        raise AssertionError("API disagrees with database: " + "; ".join(problems[:10]))
