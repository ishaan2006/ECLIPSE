"""R44 kernel cycle estimate report: explicit per-layer kernel selection, revisioned, unknown-aware [host].

Each layer names its kernel, dimensions, weight location, and optional sparsity declaration. A kernel without a
cycle model is reported as `unknown` with a reason (cycles is None). It is never counted as free, and it is never
replaced by a neighbouring kernel. A total refuses to sum when any layer is unknown, unless the caller asks for a
lower bound, which is labelled as one. Totals refuse to mix units (CPU cycles at 48 MHz and Timer 2 ticks at
32,768 Hz are not summed).

Sources of the models (both are host-side and carry no device claim):
- `plain_c_dense_int8`: compiler/estimate_kernel_cycles.py fitted constants, labelled [ESTIMATE].
- `e035_<kernel>_256x256`: CEmu measured medians for one 256x256 layer, labelled [CEmu-standin-rom], only at that
  exact shape, with archived weights unsupported and sparsity unsupported.

Estimates are per-layer kernel costs. They are not measured whole-token CEmu timing and must not be presented as
calculator speed. CLI: `python -m tools.ffn_observatory.research.kernel_cycles --layers FILE [--format json|csv]
[--output PATH] [--allow-lower-bound]`. Exit 0 on a written report, 2 on invalid input.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

from compiler.estimate_kernel_cycles import (
    ESTIMATE_LABEL,
    ESTIMATOR_REVISION,
    MEASURED_TABLE_LABEL,
    STAGE3_E035_MEDIAN_TICKS_32K,
    measured_stage3_kernel_cost_ticks_32k,
    predict_dense_int8_layer_cycles_plain_c,
)

UNIT_CPU_CYCLES_48MHZ = "cpu_cycles_48mhz"
UNIT_TIMER2_TICKS_32768HZ = "timer2_ticks_32768hz"
WEIGHT_LOCATIONS = ("ram", "archived_flash")
PLAIN_C_KERNEL_NAME = "plain_c_dense_int8"
E035_KERNEL_PREFIX = "e035_"
E035_SHAPE = (256, 256)
TOTAL_LABEL_SUFFIX_LOWER_BOUND = " lower bound"

EXCLUDED_OVERHEADS_ALWAYS = (
    "attention score and softmax work",
    "RMSNorm, RoPE, residual adds, and activation functions",
    "token embedding, sampling, and text output",
    "flash cache misses and VRAM accesses (not modelled by any revision-1 kernel)",
    "function-call and loop setup outside the modelled MAC loop",
)
REPORT_STATEMENT = (
    "Per-layer kernel cost estimates for the named kernels only. Not a measured whole-token CEmu timing. "
    "No device speed claim is made or implied."
)


@dataclass(frozen=True)
class KernelCostModel:
    kernel_name: str
    unit: str
    label: str
    source: str
    supports_archived_weights: bool
    supports_declared_sparsity: bool
    measured_shape: tuple[int, int] | None
    measured_table_key: str | None
    excluded_overheads: tuple[str, ...] = EXCLUDED_OVERHEADS_ALWAYS


def _build_kernel_cost_models() -> dict[str, KernelCostModel]:
    models = {
        PLAIN_C_KERNEL_NAME: KernelCostModel(
            kernel_name=PLAIN_C_KERNEL_NAME,
            unit=UNIT_CPU_CYCLES_48MHZ,
            label=ESTIMATE_LABEL,
            source="compiler/estimate_kernel_cycles.py:predict_dense_int8_layer_cycles_plain_c (fitted constants)",
            supports_archived_weights=True,
            # The plain-C loop visits every input, so declared sparsity is recorded but cannot lower its cost.
            supports_declared_sparsity=True,
            measured_shape=None,
            measured_table_key=None,
        )
    }
    for table_key in STAGE3_E035_MEDIAN_TICKS_32K:
        kernel_name = f"{E035_KERNEL_PREFIX}{table_key}_256x256"
        models[kernel_name] = KernelCostModel(
            kernel_name=kernel_name,
            unit=UNIT_TIMER2_TICKS_32768HZ,
            label=MEASURED_TABLE_LABEL,
            source=f"compiler/estimate_kernel_cycles.py STAGE3_E035_MEDIAN_TICKS_32K[{table_key!r}] (E035 median)",
            supports_archived_weights=False,
            supports_declared_sparsity=False,
            measured_shape=E035_SHAPE,
            measured_table_key=table_key,
        )
    return models


KERNEL_COST_MODELS: dict[str, KernelCostModel] = _build_kernel_cost_models()


def _require_positive_integer(argument_name: str, argument_value: object) -> int:
    if isinstance(argument_value, bool) or not isinstance(argument_value, int) or argument_value <= 0:
        raise ValueError(f"{argument_name} must be a positive integer (not bool), got {argument_value!r}")
    return argument_value


@dataclass(frozen=True)
class SparsityDeclaration:
    active_input_features: int | None = None
    active_output_features: int | None = None


@dataclass(frozen=True)
class LayerKernelSelection:
    layer_name: str
    kernel_name: str
    input_features: int
    output_features: int
    weights_location: str = "ram"
    sparsity: SparsityDeclaration | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.layer_name, str) or not self.layer_name.strip():
            raise ValueError(f"layer_name must be a non-empty string, got {self.layer_name!r}")
        _require_positive_integer("input_features", self.input_features)
        _require_positive_integer("output_features", self.output_features)
        if self.weights_location not in WEIGHT_LOCATIONS:
            raise ValueError(f"weights_location must be one of {WEIGHT_LOCATIONS}, got {self.weights_location!r}")
        if self.sparsity is None:
            return
        for argument_name, active_count, total in (
            ("active_input_features", self.sparsity.active_input_features, self.input_features),
            ("active_output_features", self.sparsity.active_output_features, self.output_features),
        ):
            if active_count is None:
                continue
            if isinstance(active_count, bool) or not isinstance(active_count, int) or not 0 <= active_count <= total:
                raise ValueError(f"{argument_name} must be an integer in [0, {total}], got {active_count!r}")


@dataclass(frozen=True)
class LayerCycleEstimate:
    estimator_revision: str
    layer_name: str
    kernel_name: str
    input_features: int
    output_features: int
    weights_location: str
    cycles: float | None
    unit: str | None
    label: str
    reason: str | None
    assumptions: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_unknown(self) -> bool:
        return self.cycles is None


def _unknown(selection: LayerKernelSelection, reason: str) -> LayerCycleEstimate:
    return LayerCycleEstimate(
        estimator_revision=ESTIMATOR_REVISION,
        layer_name=selection.layer_name,
        kernel_name=selection.kernel_name,
        input_features=selection.input_features,
        output_features=selection.output_features,
        weights_location=selection.weights_location,
        cycles=None,
        unit=None,
        label="unknown",
        reason=reason,
    )


def estimate_layer_kernel_cycles(selection: LayerKernelSelection) -> LayerCycleEstimate:
    """Estimate one layer. Unsupported kernels or configurations return unknown with a reason, never zero."""
    model = KERNEL_COST_MODELS.get(selection.kernel_name)
    if model is None:
        return _unknown(
            selection,
            f"kernel {selection.kernel_name!r} has no cycle model in estimator revision {ESTIMATOR_REVISION}; "
            "it is not counted as free",
        )
    if selection.weights_location == "archived_flash" and not model.supports_archived_weights:
        return _unknown(
            selection,
            f"kernel {selection.kernel_name!r} has no archived-flash weight penalty measured; "
            "its cost with archived weights is unknown",
        )
    assumptions: list[str] = []
    if selection.sparsity is not None:
        if not model.supports_declared_sparsity:
            return _unknown(
                selection,
                f"kernel {selection.kernel_name!r} has no sparsity model; declared sparsity cannot be priced",
            )
        assumptions.append(
            "declared sparsity is recorded but not applied: the plain-C loop visits every input and output"
        )
    if model.measured_shape is not None:
        if (selection.input_features, selection.output_features) != model.measured_shape:
            return _unknown(
                selection,
                f"kernel {selection.kernel_name!r} was measured only at {model.measured_shape}; "
                f"{(selection.input_features, selection.output_features)} is not extrapolated",
            )
        assumptions.append(
            "measured CEmu median for this shape; the table does not record weight placement or input sparsity"
        )
        cycles = float(
            measured_stage3_kernel_cost_ticks_32k(
                model.measured_table_key, selection.input_features, selection.output_features
            )
        )
    else:
        cycles = predict_dense_int8_layer_cycles_plain_c(
            selection.input_features,
            selection.output_features,
            weights_are_in_archived_flash=selection.weights_location == "archived_flash",
        )
    return LayerCycleEstimate(
        estimator_revision=ESTIMATOR_REVISION,
        layer_name=selection.layer_name,
        kernel_name=selection.kernel_name,
        input_features=selection.input_features,
        output_features=selection.output_features,
        weights_location=selection.weights_location,
        cycles=cycles,
        unit=model.unit,
        label=model.label,
        reason=None,
        assumptions=tuple(assumptions),
    )


@dataclass(frozen=True)
class TotalCycleEstimate:
    value: float | None
    unit: str | None
    label: str
    is_lower_bound: bool
    reason: str | None
    counted_layer_names: tuple[str, ...]
    unknown_layer_names: tuple[str, ...]


def total_layer_cycle_estimates(
    estimates: Sequence[LayerCycleEstimate], allow_lower_bound: bool = False
) -> TotalCycleEstimate:
    """Sum layer estimates. Refuses when units differ or any layer is unknown, unless a labelled lower bound is requested.

    A total with no known components is None, never 0.
    """
    if not estimates:
        raise ValueError("at least one layer estimate is required")
    known = [estimate for estimate in estimates if estimate.cycles is not None]
    unknown_names = tuple(estimate.layer_name for estimate in estimates if estimate.cycles is None)
    counted_names = tuple(estimate.layer_name for estimate in known)
    units = sorted({estimate.unit for estimate in known})
    if len(units) > 1:
        return TotalCycleEstimate(
            value=None,
            unit=None,
            label=ESTIMATE_LABEL,
            is_lower_bound=False,
            reason=f"refused: components mix units {units}; totals are not summed across units",
            counted_layer_names=counted_names,
            unknown_layer_names=unknown_names,
        )
    if unknown_names and not allow_lower_bound:
        return TotalCycleEstimate(
            value=None,
            unit=None,
            label=ESTIMATE_LABEL,
            is_lower_bound=False,
            reason=(
                f"refused: {len(unknown_names)} unknown layer(s) {list(unknown_names)}; "
                "pass allow_lower_bound for a labelled lower bound"
            ),
            counted_layer_names=counted_names,
            unknown_layer_names=unknown_names,
        )
    if not known:
        return TotalCycleEstimate(
            value=None,
            unit=None,
            label=ESTIMATE_LABEL,
            is_lower_bound=False,
            reason="no known components; the total is undefined (not zero)",
            counted_layer_names=counted_names,
            unknown_layer_names=unknown_names,
        )
    value = sum(estimate.cycles for estimate in known)
    if not unknown_names:
        return TotalCycleEstimate(
            value=value,
            unit=units[0],
            label=ESTIMATE_LABEL,
            is_lower_bound=False,
            reason=None,
            counted_layer_names=counted_names,
            unknown_layer_names=unknown_names,
        )
    return TotalCycleEstimate(
        value=value,
        unit=units[0],
        label=ESTIMATE_LABEL + TOTAL_LABEL_SUFFIX_LOWER_BOUND,
        is_lower_bound=True,
        reason=f"lower bound: excludes unknown layer(s) {list(unknown_names)}",
        counted_layer_names=counted_names,
        unknown_layer_names=unknown_names,
    )


def build_kernel_cycle_report(
    selections: Sequence[LayerKernelSelection], allow_lower_bound: bool = False
) -> dict:
    """Return a JSON-ready report. Unknown values are null with a reason, never zero."""
    if not selections:
        raise ValueError("at least one layer selection is required")
    estimates = [estimate_layer_kernel_cycles(selection) for selection in selections]
    total = total_layer_cycle_estimates(estimates, allow_lower_bound=allow_lower_bound)
    return {
        "estimator_revision": ESTIMATOR_REVISION,
        "report_label": ESTIMATE_LABEL,
        "statement": REPORT_STATEMENT,
        "layers": [
            {
                "layer_name": estimate.layer_name,
                "kernel_name": estimate.kernel_name,
                "input_features": estimate.input_features,
                "output_features": estimate.output_features,
                "weights_location": estimate.weights_location,
                "cycles": estimate.cycles,
                "unit": estimate.unit,
                "label": estimate.label,
                "reason": estimate.reason,
                "assumptions": list(estimate.assumptions),
            }
            for estimate in estimates
        ],
        "total": {
            "cycles": total.value,
            "unit": total.unit,
            "label": total.label,
            "is_lower_bound": total.is_lower_bound,
            "reason": total.reason,
            "counted_layer_names": list(total.counted_layer_names),
            "unknown_layer_names": list(total.unknown_layer_names),
        },
        "excluded_overheads": list(EXCLUDED_OVERHEADS_ALWAYS),
    }


CSV_COLUMNS = (
    "estimator_revision",
    "layer_name",
    "kernel_name",
    "input_features",
    "output_features",
    "weights_location",
    "cycles",
    "unit",
    "label",
    "reason",
)


def report_to_csv(report: dict) -> str:
    """Render the report as CSV. Unknown cycles are an empty cell, so they never read as 0."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    revision = report["estimator_revision"]
    for layer in report["layers"]:
        writer.writerow(
            [
                revision,
                layer["layer_name"],
                layer["kernel_name"],
                layer["input_features"],
                layer["output_features"],
                layer["weights_location"],
                "" if layer["cycles"] is None else repr(layer["cycles"]),
                layer["unit"] or "",
                layer["label"],
                layer["reason"] or "",
            ]
        )
    total = report["total"]
    writer.writerow(
        [
            revision,
            "TOTAL",
            "",
            "",
            "",
            "",
            "" if total["cycles"] is None else repr(total["cycles"]),
            total["unit"] or "",
            total["label"],
            total["reason"] or "",
        ]
    )
    return buffer.getvalue()


def _parse_layer_entry(entry: object, position: int) -> LayerKernelSelection:
    allowed_keys = {"layer_name", "kernel_name", "input_features", "output_features", "weights_location", "sparsity"}
    if not isinstance(entry, dict):
        raise TypeError(f"layer entry {position} must be a JSON object, got {type(entry).__name__}")
    unknown_keys = sorted(set(entry) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"layer entry {position} has unknown keys {unknown_keys}")
    sparsity_entry = entry.get("sparsity")
    sparsity = None
    if sparsity_entry is not None:
        if not isinstance(sparsity_entry, dict) or set(sparsity_entry) - {
            "active_input_features",
            "active_output_features",
        }:
            raise ValueError(f"layer entry {position} sparsity must hold only active_input/output_features")
        sparsity = SparsityDeclaration(
            active_input_features=sparsity_entry.get("active_input_features"),
            active_output_features=sparsity_entry.get("active_output_features"),
        )
    return LayerKernelSelection(
        layer_name=entry.get("layer_name"),
        kernel_name=entry.get("kernel_name"),
        input_features=entry.get("input_features"),
        output_features=entry.get("output_features"),
        weights_location=entry.get("weights_location", "ram"),
        sparsity=sparsity,
    )


def load_layer_selections(path: str) -> list[LayerKernelSelection]:
    """Load a JSON list of layer objects. Missing required keys and unknown keys are errors."""
    with open(path, encoding="utf-8") as layers_file:
        document = json.load(layers_file)
    if not isinstance(document, list) or not document:
        raise ValueError("layers file must contain a non-empty JSON list")
    return [_parse_layer_entry(entry, position) for position, entry in enumerate(document)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R44 kernel cycle estimate report [host, ESTIMATE].")
    parser.add_argument("--layers", required=True, help="JSON list of layer kernel selections")
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--output", help="output file; stdout when omitted")
    parser.add_argument("--allow-lower-bound", action="store_true", help="report a labelled lower bound over unknowns")
    arguments = parser.parse_args(argv)
    try:
        report = build_kernel_cycle_report(
            load_layer_selections(arguments.layers), allow_lower_bound=arguments.allow_lower_bound
        )
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n" if arguments.format == "json" else report_to_csv(report)
    if arguments.output:
        with open(arguments.output, "w", encoding="utf-8") as output_file:
            output_file.write(rendered)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
