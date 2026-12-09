"""Read-only persistence integrity checks for a saved run (state register: reconciliation; spec sections 3 and 5).

Every check is an invariant the stored aggregates must satisfy regardless of the model. A violation means the
stored evidence is inconsistent and must not be interpreted. The verifier never repairs data.
"""

from __future__ import annotations

from math import isnan
from pathlib import Path

from tools.ffn_observatory.identity import BANK_KIND_ANCHOR, BANK_KIND_ROUTED
from tools.ffn_observatory.storage import RunStore, reconcile_interrupted_run


def verify_run(run_directory: Path) -> dict:
    """Return {"status": effective status, "violations": [...], "checks": n}. Empty violations means consistent."""
    run_directory = Path(run_directory)
    status = reconcile_interrupted_run(run_directory)
    store = RunStore.open(run_directory)
    violations: list[str] = []
    checks = 0
    try:
        manifest = store.read_manifest()
        checks += 1
        if manifest["status"] != store.run_status():
            violations.append(f"manifest status {manifest['status']!r} != database status {store.run_status()!r}")
        epsilon = store.run_epsilon()
        # Batch-level partition: every committed batch contributes its valid rows to every layer exactly once.
        layer_rows = store.layer_opportunities()
        expected_rows = int(store._scalar("SELECT COALESCE(SUM(observation_row_count), 0) FROM committed_batches"))
        for layer_index, opportunities in layer_rows.items():
            checks += 1
            if opportunities != expected_rows:
                violations.append(
                    f"layer {layer_index}: opportunities {opportunities} != committed valid rows {expected_rows}"
                )
        banks = store.bank_rows()
        for layer_index in layer_rows:
            routed = [b for b in banks if b.layer_index == layer_index and b.bank_kind == BANK_KIND_ROUTED]
            checks += 1
            if routed:
                total = sum(store.read_bank_accumulator(b.bank_identifier).bank_opportunities for b in routed)
                if total != layer_rows[layer_index]:
                    violations.append(
                        f"layer {layer_index}: routed opportunities sum {total} != layer opportunities"
                        f" {layer_rows[layer_index]}"
                    )
            for bank in banks:
                if bank.layer_index == layer_index and bank.bank_kind == BANK_KIND_ANCHOR:
                    checks += 1
                    anchor_opportunities = store.read_bank_accumulator(bank.bank_identifier).bank_opportunities
                    if anchor_opportunities != layer_rows[layer_index]:
                        violations.append(f"{bank.bank_identifier}: anchor opportunities != layer opportunities")
        for bank in banks:
            accumulator = store.read_bank_accumulator(bank.bank_identifier)
            opportunities = accumulator.bank_opportunities
            for index in range(accumulator.neuron_count):
                checks += 1
                label = f"{bank.bank_identifier} neuron {index}"
                finite = int(accumulator.finite_count[index])
                if finite + int(accumulator.nonfinite_count[index]) != opportunities:
                    violations.append(f"{label}: finite + nonfinite != bank opportunities")
                signed = (
                    int(accumulator.positive_count[index])
                    + int(accumulator.negative_count[index])
                    + int(accumulator.zero_count[index])
                )
                if signed != finite:
                    violations.append(f"{label}: positive + negative + zero != finite")
                if int(accumulator.activation_count[index]) > finite:
                    violations.append(f"{label}: activations exceed finite observations")
                if int(accumulator.nonfinite_count[index]) != 0:
                    violations.append(f"{label}: nonfinite values recorded under the fail policy")
                for name, array in accumulator.optional_counts.items():
                    if int(array[index]) > opportunities:
                        violations.append(f"{label}: {name} exceeds bank opportunities")
                moments_null = finite == 0
                for name in ("mean", "m2", "minimum", "maximum"):
                    value = getattr(accumulator, name)[index]
                    if isnan(value) != moments_null:
                        violations.append(f"{label}: {name} is null iff no finite value must hold")
                        break
                if accumulator.epsilon != epsilon:
                    violations.append(f"{label}: epsilon differs from the run epsilon")
        return {
            "status": status,
            "violations": violations,
            "checks": checks,
            "run_id": manifest["run_id"],
            "result_label": manifest["result_label"],
        }
    finally:
        store.close()
