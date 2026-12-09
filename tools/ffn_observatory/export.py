"""Read-only views over a saved run: neuron records, rates, and CSV export (contract F07/F08 read side).

Rules enforced here:
- A zero denominator yields a null rate, displayed as "not observed", never 0.
- Unavailable stage counters are null (empty in CSV), never zero.
- Integer counts stay exact (Python ints, printed as decimal strings).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from tools.ffn_observatory.aggregate import OPTIONAL_COUNT_NAMES
from tools.ffn_observatory.identity import BankTopology
from tools.ffn_observatory.research.split_access import check_run_split_access
from tools.ffn_observatory.storage import RunStore

CSV_COLUMNS = (
    "bank_identifier",
    "layer_index",
    "bank_kind",
    "expert_index",
    "neuron_index",
    "bank_opportunities",
    "layer_opportunities",
    "finite_count",
    "nonfinite_count",
    "activation_count",
    "conditional_rate",
    "global_rate",
    "positive_count",
    "negative_count",
    "zero_count",
    *OPTIONAL_COUNT_NAMES,
    "mean",
    "m2",
    "minimum",
    "maximum",
    "sum_abs",
    "active_sum",
    "active_abs_sum",
    "epsilon",
    "result_label",
    "scope",
)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _nullable_float(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def bank_neuron_records(store: RunStore, bank: BankTopology, manifest: dict) -> list[dict]:
    """One record per neuron of one bank, with rates computed from exact counts and their own denominators."""
    accumulator = store.read_bank_accumulator(bank.bank_identifier)
    layer_opportunities = store.layer_opportunities()[bank.layer_index]
    records = []
    for neuron_index in range(accumulator.neuron_count):
        activation = int(accumulator.activation_count[neuron_index])
        record = {
            "bank_identifier": bank.bank_identifier,
            "layer_index": bank.layer_index,
            "bank_kind": bank.bank_kind,
            "expert_index": bank.expert_index,
            "neuron_index": neuron_index,
            "bank_opportunities": accumulator.bank_opportunities,
            "layer_opportunities": layer_opportunities,
            "finite_count": int(accumulator.finite_count[neuron_index]),
            "nonfinite_count": int(accumulator.nonfinite_count[neuron_index]),
            "activation_count": activation,
            "conditional_rate": _rate(activation, accumulator.bank_opportunities),
            "global_rate": _rate(activation, layer_opportunities),
            "positive_count": int(accumulator.positive_count[neuron_index]),
            "negative_count": int(accumulator.negative_count[neuron_index]),
            "zero_count": int(accumulator.zero_count[neuron_index]),
            "mean": _nullable_float(accumulator.mean[neuron_index]),
            "m2": _nullable_float(accumulator.m2[neuron_index]),
            "minimum": _nullable_float(accumulator.minimum[neuron_index]),
            "maximum": _nullable_float(accumulator.maximum[neuron_index]),
            "sum_abs": float(accumulator.sum_abs[neuron_index]),
            "active_sum": float(accumulator.active_sum[neuron_index]),
            "active_abs_sum": float(accumulator.active_abs_sum[neuron_index]),
            "epsilon": accumulator.epsilon,
            "result_label": manifest["result_label"],
            "scope": manifest["scope"],
        }
        for name in OPTIONAL_COUNT_NAMES:
            if name in accumulator.optional_counts:
                record[name] = int(accumulator.optional_counts[name][neuron_index])
            else:
                record[name] = None
        records.append(record)
    return records


def find_bank(store: RunStore, bank_identifier: str) -> BankTopology:
    for bank in store.bank_rows():
        if bank.bank_identifier == bank_identifier:
            return bank
    raise ValueError(f"run has no bank {bank_identifier!r}")


def export_csv(
    run_directory: Path,
    output_path: Path,
    *,
    principal: str = "export",
    policy: object | None = None,
    log_path: Path | None = None,
) -> int:
    """Write every neuron of every bank. Refuses to overwrite an existing file. Returns rows written.

    Enforces split-access guard if the run touches protected splits (probe, final_eval).
    """
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    store = RunStore.open(run_directory)
    try:
        manifest = store.read_manifest()
        # Enforce split-access guard if the run is for a protected split
        check_run_split_access(
            manifest,
            principal=principal,
            purpose="export_csv",
            policy=policy,  # type: ignore[arg-type]
            log_path=log_path,
        )
        rows = 0
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            with temporary_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for bank in store.bank_rows():
                    for record in bank_neuron_records(store, bank, manifest):
                        writer.writerow({column: _csv_value(record.get(column)) for column in CSV_COLUMNS})
                        rows += 1
            temporary_path.replace(output_path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)  # never leave a partial export behind
            raise
        return rows
    finally:
        store.close()


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)
