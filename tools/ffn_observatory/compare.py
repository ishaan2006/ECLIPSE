"""Deterministic, denominator-aware comparison of saved FFN Observatory runs."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .storage import DATABASE_FILE_NAME, MANIFEST_FILE_NAME


@dataclass(frozen=True)
class ComparisonSpec:
    """Immutable declaration of the two runs and the requested alignment."""

    source_run_ids: tuple[str, str]
    alignment_mode: str = "bank_neuron_index"
    metric_deltas: tuple[str, ...] = ("activation_count", "conditional_rate", "global_rate", "mean")

    def __post_init__(self) -> None:
        if len(self.source_run_ids) != 2 or any(not value for value in self.source_run_ids):
            raise ValueError("source_run_ids must contain exactly two nonempty run IDs")
        if self.alignment_mode != "bank_neuron_index":
            raise ValueError("alignment_mode must be 'bank_neuron_index'")


def _open(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)


def _run(path: Path) -> dict[str, Any]:
    with (path / MANIFEST_FILE_NAME).open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with _open(path / DATABASE_FILE_NAME) as db:
        record = db.execute("SELECT run_id, epsilon, metadata_json FROM runs").fetchone()
        if record is None:
            raise ValueError(f"run database at {path} has no run record")
        banks = db.execute(
            "SELECT bank_identifier, layer_index, bank_kind, expert_index, neuron_count, bank_opportunities, "
            "stage_capabilities_json, quantization_json FROM banks ORDER BY bank_identifier"
        ).fetchall()
        layers = dict(db.execute("SELECT layer_index, opportunities FROM layer_stats ORDER BY layer_index"))
        neuron_rows = db.execute(
            "SELECT bank_identifier, neuron_index, finite_count, nonfinite_count, activation_count, "
            "positive_count, negative_count, zero_count, sum_abs, active_sum, active_abs_sum, mean, m2, minimum, maximum "
            "FROM neuron_stats ORDER BY bank_identifier, neuron_index"
        ).fetchall()
    bank_map = {}
    for row in banks:
        bank_map[row[0]] = {
            "bank_identifier": row[0], "layer_index": row[1], "bank_kind": row[2], "expert_index": row[3],
            "neuron_count": row[4], "bank_opportunities": row[5],
            "stage_capabilities": None if row[6] is None else json.loads(row[6]),
            "quantization": None if row[7] is None else json.loads(row[7]),
            "neurons": {},
        }
    fields = ("finite_count", "nonfinite_count", "activation_count", "positive_count", "negative_count", "zero_count",
              "sum_abs", "active_sum", "active_abs_sum", "mean", "m2", "minimum", "maximum")
    for row in neuron_rows:
        bank = bank_map[row[0]]
        neuron = dict(zip(fields, row[2:], strict=True))
        neuron["neuron_index"] = row[1]
        neuron["conditional_rate"] = None if bank["bank_opportunities"] == 0 else neuron["activation_count"] / bank["bank_opportunities"]
        layer_count = layers[bank["layer_index"]]
        neuron["global_rate"] = None if layer_count == 0 else neuron["activation_count"] / layer_count
        bank["neurons"][row[1]] = neuron
    return {"run_id": record[0], "epsilon": record[1], "metadata": json.loads(record[2]), "manifest": manifest,
            "banks": bank_map, "layer_opportunities": layers}


def _semantics(run: Mapping[str, Any]) -> dict[str, Any]:
    manifest = run["manifest"]
    return {
        "adapter": manifest.get("adapter"),
        "epsilon": run["epsilon"],
        "stage": manifest.get("stage", manifest.get("execution_stage")),
        "scope": manifest.get("scope"),
    }


def compare_runs(
    left_path: Path | str,
    right_path: Path | str,
    *,
    spec: ComparisonSpec | None = None,
) -> dict[str, Any]:
    """Compare compatible banks and preserve unpaired values when routing/topology differs.

    Paths must each point to one saved run directory. Rates retain their bank and layer
    denominators independently; count deltas are emitted only when both banks were visited.
    """
    left, right = _run(Path(left_path)), _run(Path(right_path))
    requested = spec or ComparisonSpec((left["run_id"], right["run_id"]))
    if requested.source_run_ids != (left["run_id"], right["run_id"]):
        raise ValueError("comparison source_run_ids do not match the supplied runs")
    ls, rs = _semantics(left), _semantics(right)
    semantic_mismatches = [key for key in ("adapter", "epsilon", "stage", "scope") if ls[key] != rs[key]]
    left_topology = {key: (b["layer_index"], b["bank_kind"], b["expert_index"], b["neuron_count"]) for key, b in left["banks"].items()}
    right_topology = {key: (b["layer_index"], b["bank_kind"], b["expert_index"], b["neuron_count"]) for key, b in right["banks"].items()}
    shared = sorted(left_topology.keys() & right_topology.keys())
    topology_mismatches = sorted(key for key in shared if left_topology[key] != right_topology[key])
    matched_topology = not (left_topology.keys() - right_topology.keys() or right_topology.keys() - left_topology.keys() or topology_mismatches)
    compatible = not semantic_mismatches
    results = []
    for bank_id in sorted(left["banks"].keys() | right["banks"].keys()):
        lb, rb = left["banks"].get(bank_id), right["banks"].get(bank_id)
        bank_compatible = compatible and matched_topology and lb is not None and rb is not None
        routing_changed = bool(lb and rb and lb["bank_kind"] == "routed" and lb["bank_opportunities"] != rb["bank_opportunities"])
        lnums = lb["neurons"] if lb else {}
        rnums = rb["neurons"] if rb else {}
        neurons = []
        for index in sorted(lnums.keys() | rnums.keys()):
            lv, rv = lnums.get(index), rnums.get(index)
            paired = bank_compatible and lv is not None and rv is not None and lb["bank_opportunities"] > 0 and rb["bank_opportunities"] > 0
            deltas = {}
            if paired:
                for metric in requested.metric_deltas:
                    a, b = lv.get(metric), rv.get(metric)
                    deltas[metric] = None if a is None or b is None else b - a
            neurons.append({"neuron_index": index, "left": lv, "right": rv, "paired": paired, "deltas": deltas})
        results.append({"bank_identifier": bank_id, "left_opportunities": None if lb is None else lb["bank_opportunities"],
                        "right_opportunities": None if rb is None else rb["bank_opportunities"],
                        "left_layer_opportunities": None if lb is None else left["layer_opportunities"][lb["layer_index"]],
                        "right_layer_opportunities": None if rb is None else right["layer_opportunities"][rb["layer_index"]],
                        "compatible": bank_compatible, "routing_changed": routing_changed, "neurons": neurons})
    return {"specification": requested, "source_run_ids": requested.source_run_ids,
            "compatibility": {"compatible": compatible and matched_topology, "semantic_mismatches": semantic_mismatches,
                              "topology_matches": matched_topology,
                              "missing_left_banks": sorted(right["banks"].keys() - left["banks"].keys()),
                              "missing_right_banks": sorted(left["banks"].keys() - right["banks"].keys()),
                              "mismatched_banks": topology_mismatches,
                              "left_semantics": ls, "right_semantics": rs},
            "controlled_comparison": compatible and matched_topology and
                left["manifest"].get("provenance", {}).get("corpus_sha256") == right["manifest"].get("provenance", {}).get("corpus_sha256") and
                left["manifest"].get("provenance", {}).get("tokenizer_sha256") == right["manifest"].get("provenance", {}).get("tokenizer_sha256"),
            "banks": results}
