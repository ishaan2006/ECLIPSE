"""R112 Kernel versus in-model timing comparison [host].

Joins isolated kernel timings and estimates (R44) with full-model CEmu timings (R111),
keeping measured and estimated labels strictly separated, quantifying per-layer and
model-wide integration overhead, and analyzing disappearing gains (Amdahl's law /
integration overhead erosion).

Non-negotiable contracts:
- Label mixing refused: kernel and full-model labels are never blended into a single
  synthetic label. Strict policy refuses comparisons across different labels when requested.
- Missing side -> unknown: if a layer is missing in either the kernel or model side,
  its overhead is None (unknown), not 0.
- Null versus zero: an unmeasured or missing cycle boundary is None (unknown), while
  an instantaneous or 0-cycle boundary is 0.0 (finite zero).
- No isolated win promoted as end-to-end result: isolated kernel speedups cannot be
  promoted as full-model or calculator wins without full-model evidence.
- No device claims: labels are [host], [ESTIMATE], or [CEmu-standin-rom]. Never [device].
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from compiler.estimate_kernel_cycles import ESTIMATE_LABEL
from tools.ffn_observatory.research.emulator import (
    MEASUREMENT_LABEL as CEMU_MEASUREMENT_LABEL,
)
from tools.ffn_observatory.research.kernel_cycles import (
    UNIT_CPU_CYCLES_48MHZ,
    LayerCycleEstimate,
    LayerKernelSelection,
    build_kernel_cycle_report,
    estimate_layer_kernel_cycles,
)

SCHEMA_VERSION = "r112-kernel-vs-model-v1"
DISCLAIMER_NO_E2E_PROMOTION = (
    "Isolated kernel speedups must not be promoted as end-to-end model speedups. "
    "Full-model timing is required to evaluate actual realized speedups on target."
)
DISCLAIMER_NO_DEVICE = (
    "No physical calculator measurement is claimed or implied. "
    "All numbers are host estimates [ESTIMATE] or emulator traces [CEmu-standin-rom]."
)

STATUS_COMPLETED = "completed"
STATUS_REFUSED = "refused"
STATUS_INCONSISTENT = "inconsistent"

LAYER_STATUS_MATCHED = "matched"
LAYER_STATUS_MISSING_KERNEL = "missing_kernel"
LAYER_STATUS_MISSING_MODEL = "missing_model"
LAYER_STATUS_KERNEL_UNKNOWN = "kernel_unknown"
LAYER_STATUS_MODEL_UNKNOWN = "model_unknown"
LAYER_STATUS_INCOMPATIBLE_UNITS = "incompatible_units"


class LabelMixingRefusedError(ValueError):
    """Raised when label mixing is strictly forbidden or when an illegal label blend is attempted."""


class ForbiddenPromotionError(ValueError):
    """Raised when an isolated kernel win is illegally promoted as an end-to-end result."""


class UnitMismatchError(ValueError):
    """Raised when kernel and model cycle units are incompatible."""


@dataclass(frozen=True)
class LayerTimingJoin:
    """Join record for a single model layer between isolated kernel and in-model execution."""

    layer_name: str
    kernel_name: str | None
    kernel_cycles: float | None
    kernel_unit: str | None
    kernel_label: str | None
    model_cycles: float | None
    model_unit: str | None
    model_label: str | None
    layer_status: str
    integration_overhead_cycles: float | None
    integration_overhead_ratio: float | None
    kernel_fraction_of_layer: float | None
    input_features: int | None = None
    output_features: int | None = None
    weights_location: str | None = None
    notes: str | None = None

    @property
    def is_matched(self) -> bool:
        return self.layer_status == LAYER_STATUS_MATCHED

    @property
    def is_unknown(self) -> bool:
        return self.integration_overhead_cycles is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelTimingJoin:
    """Full-model comparison joining isolated kernel estimates and full-model timing."""

    schema_version: str
    timestamp_utc: str
    status: str
    reason: str | None
    comparison_label: str
    kernel_label: str
    model_label: str
    is_mixed_label: bool
    unit: str | None
    total_kernel_cycles: float | None
    total_model_cycles: float | None
    total_model_layer_cycles: float | None
    total_integration_overhead_cycles: float | None
    total_integration_overhead_ratio: float | None
    kernel_fraction_of_model: float | None
    unattributed_model_overhead_cycles: float | None
    layer_joins: list[LayerTimingJoin]
    matched_layer_count: int
    missing_kernel_count: int
    missing_model_count: int
    unknown_count: int
    allow_lower_bound: bool
    is_lower_bound: bool
    promotes_isolated_win_as_e2e: bool = False
    disclaimers: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "status": self.status,
            "reason": self.reason,
            "comparison_label": self.comparison_label,
            "kernel_label": self.kernel_label,
            "model_label": self.model_label,
            "is_mixed_label": self.is_mixed_label,
            "unit": self.unit,
            "total_kernel_cycles": self.total_kernel_cycles,
            "total_model_cycles": self.total_model_cycles,
            "total_model_layer_cycles": self.total_model_layer_cycles,
            "total_integration_overhead_cycles": self.total_integration_overhead_cycles,
            "total_integration_overhead_ratio": self.total_integration_overhead_ratio,
            "kernel_fraction_of_model": self.kernel_fraction_of_model,
            "unattributed_model_overhead_cycles": self.unattributed_model_overhead_cycles,
            "matched_layer_count": self.matched_layer_count,
            "missing_kernel_count": self.missing_kernel_count,
            "missing_model_count": self.missing_model_count,
            "unknown_count": self.unknown_count,
            "allow_lower_bound": self.allow_lower_bound,
            "is_lower_bound": self.is_lower_bound,
            "promotes_isolated_win_as_e2e": self.promotes_isolated_win_as_e2e,
            "disclaimers": list(self.disclaimers),
            "limitations": list(self.limitations),
            "layers": [layer.to_dict() for layer in self.layer_joins],
        }


@dataclass(frozen=True)
class DisappearingGainsReport:
    """Analysis of isolated kernel speedup vs realized end-to-end full-model speedup."""

    schema_version: str
    timestamp_utc: str
    baseline_kernel_cycles: float
    optimized_kernel_cycles: float
    isolated_kernel_speedup: float
    baseline_model_cycles: float
    optimized_model_cycles: float
    realized_e2e_speedup: float
    predicted_amdahl_speedup: float
    kernel_fraction_of_baseline: float
    baseline_integration_overhead_cycles: float
    optimized_integration_overhead_cycles: float
    integration_overhead_growth_cycles: float
    gains_disappeared: bool
    promotes_isolated_win_as_e2e: bool
    status_summary: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_numeric_cycle(name: str, value: object, allow_none: bool = True) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} cannot be None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a numeric int or float (not bool), got {value!r}")
    if value < 0:
        raise ValueError(f"{name} cannot be negative, got {value}")
    return float(value)


def _extract_layer_estimates(kernel_input: Any) -> list[dict[str, Any]]:
    """Extract normalized per-layer kernel estimates from various input forms."""
    if isinstance(kernel_input, dict):
        if "layers" in kernel_input and isinstance(kernel_input["layers"], list):
            return kernel_input["layers"]
        # Dict mapping layer_name to dict or LayerCycleEstimate
        extracted = []
        for name, val in kernel_input.items():
            if isinstance(val, LayerCycleEstimate):
                extracted.append(asdict(val))
            elif isinstance(val, dict):
                row = dict(val)
                row.setdefault("layer_name", name)
                extracted.append(row)
        return extracted

    if isinstance(kernel_input, (list, tuple)):
        extracted = []
        for item in kernel_input:
            if isinstance(item, LayerCycleEstimate):
                extracted.append(asdict(item))
            elif isinstance(item, LayerKernelSelection):
                est = estimate_layer_kernel_cycles(item)
                extracted.append(asdict(est))
            elif isinstance(item, dict):
                extracted.append(item)
            else:
                raise TypeError(f"Unsupported kernel layer item: {type(item)}")
        return extracted

    raise TypeError(f"Unsupported kernel_input type: {type(kernel_input)}")


def _extract_model_layers_and_total(
    model_input: Any,
) -> tuple[dict[str, dict[str, Any]], float | None, str | None, str]:
    """Extract normalized in-model per-layer records and total cycles from R111 artifacts or dicts.

    Returns:
        (layer_dict, total_model_cycles, model_unit, model_label)
    """
    model_label = CEMU_MEASUREMENT_LABEL
    model_unit = UNIT_CPU_CYCLES_48MHZ
    total_model_cycles: float | None = None
    layer_dict: dict[str, dict[str, Any]] = {}

    if hasattr(model_input, "to_dict"):
        model_input = model_input.to_dict()

    if isinstance(model_input, dict):
        if "label" in model_input and isinstance(model_input["label"], str):
            model_label = model_input["label"]

        # If it's a full TimingArtifact from emulator.py
        if "token_timings" in model_input and isinstance(model_input["token_timings"], list):
            # Take total from first token or mean of token cycles if present
            cycles_list = [
                t["cycles"] for t in model_input["token_timings"] if t.get("cycles") is not None
            ]
            if cycles_list:
                total_model_cycles = float(cycles_list[0])
            if model_input["token_timings"]:
                model_unit = model_input["token_timings"][0].get("unit", model_unit)

        if "reconciliation" in model_input and isinstance(model_input["reconciliation"], dict):
            recon = model_input["reconciliation"]
            if total_model_cycles is None and recon.get("total_cycles") is not None:
                total_model_cycles = float(recon["total_cycles"])
            if recon.get("unit"):
                model_unit = recon["unit"]

        if "total_cycles" in model_input and model_input["total_cycles"] is not None:
            total_model_cycles = float(model_input["total_cycles"])

        if "layer_timings" in model_input and isinstance(model_input["layer_timings"], list):
            for entry in model_input["layer_timings"]:
                lname = entry.get("layer_name")
                if lname:
                    layer_dict[str(lname)] = {
                        "layer_name": str(lname),
                        "cycles": _validate_numeric_cycle(f"model layer {lname}", entry.get("cycles")),
                        "unit": entry.get("unit", model_unit),
                        "label": entry.get("label", model_label),
                    }
        elif "layers" in model_input and isinstance(model_input["layers"], dict):
            for lname, val in model_input["layers"].items():
                layer_dict[str(lname)] = {
                    "layer_name": str(lname),
                    "cycles": _validate_numeric_cycle(f"model layer {lname}", val),
                    "unit": model_unit,
                    "label": model_label,
                }
        elif "layer_cycles" in model_input and isinstance(model_input["layer_cycles"], dict):
            for lname, val in model_input["layer_cycles"].items():
                layer_dict[str(lname)] = {
                    "layer_name": str(lname),
                    "cycles": _validate_numeric_cycle(f"model layer {lname}", val),
                    "unit": model_unit,
                    "label": model_label,
                }
        return layer_dict, total_model_cycles, model_unit, model_label

    if isinstance(model_input, (list, tuple)):
        for item in model_input:
            if hasattr(item, "layer_name"):
                lname = item.layer_name
                lcyc = getattr(item, "cycles", None)
                lunit = getattr(item, "unit", model_unit)
                layer_dict[str(lname)] = {
                    "layer_name": str(lname),
                    "cycles": _validate_numeric_cycle(f"model layer {lname}", lcyc),
                    "unit": lunit,
                    "label": model_label,
                }
        return layer_dict, None, model_unit, model_label

    raise TypeError(f"Unsupported model_input type: {type(model_input)}")


def join_kernel_and_model_timings(
    kernel_input: Any,
    model_input: Any,
    *,
    refuse_mixed_labels: bool = False,
    allow_lower_bound: bool = False,
    total_model_cycles_override: float | None = None,
) -> ModelTimingJoin:
    """Join isolated kernel timings to full-model CEmu timings per layer and model-wide.

    Rules:
    - Missing side -> unknown: missing kernel or model layer yields None overhead.
    - Null vs zero: 0.0 cycles is finite zero; None is unknown.
    - Label mixing refused: kernel and model labels remain distinct. If refuse_mixed_labels
      is True, fails when kernel_label != model_label.
    - Incompatible units: refuses direct subtraction if units differ (e.g. CPU cycles vs 32kHz ticks).
    """
    timestamp_utc = datetime.now(UTC).isoformat()
    kernel_layers = _extract_layer_estimates(kernel_input)
    model_layers, extracted_total_model, model_unit, model_label = _extract_model_layers_and_total(
        model_input
    )

    if total_model_cycles_override is not None:
        total_model_cycles = _validate_numeric_cycle(
            "total_model_cycles_override", total_model_cycles_override, allow_none=False
        )
    else:
        total_model_cycles = extracted_total_model

    kernel_dict: dict[str, dict[str, Any]] = {}
    kernel_labels_set: set[str] = set()
    kernel_units_set: set[str] = set()

    for row in kernel_layers:
        lname = str(row["layer_name"])
        kernel_dict[lname] = row
        lbl = row.get("label") or ESTIMATE_LABEL
        kernel_labels_set.add(lbl)
        unit = row.get("unit")
        if unit:
            kernel_units_set.add(unit)

    kernel_label = next(iter(kernel_labels_set)) if len(kernel_labels_set) == 1 else "mixed_kernel_labels"
    is_mixed_label = kernel_label != model_label

    # Check strict label policy
    if refuse_mixed_labels and is_mixed_label:
        raise LabelMixingRefusedError(
            f"Label mixing refused by policy: kernel label is {kernel_label!r} while model label is {model_label!r}."
        )

    all_layer_names = sorted(set(kernel_dict.keys()) | set(model_layers.keys()))
    layer_joins: list[LayerTimingJoin] = []

    matched_count = 0
    missing_kernel_count = 0
    missing_model_count = 0
    unknown_count = 0

    known_kernel_cycles_sum = 0.0
    all_kernel_cycles_valid = True
    known_model_layer_cycles_sum = 0.0
    all_model_layer_cycles_valid = True

    for lname in all_layer_names:
        k_row = kernel_dict.get(lname)
        m_row = model_layers.get(lname)

        k_name = k_row.get("kernel_name") if k_row else None
        k_cyc = _validate_numeric_cycle(f"kernel layer {lname}", k_row.get("cycles")) if k_row else None
        k_unit = k_row.get("unit") if k_row else None
        k_lbl = k_row.get("label") if k_row else None

        m_cyc = _validate_numeric_cycle(f"model layer {lname}", m_row.get("cycles")) if m_row else None
        m_unit = m_row.get("unit") if m_row else model_unit
        m_lbl = m_row.get("label") if m_row else model_label

        in_feat = k_row.get("input_features") if k_row else None
        out_feat = k_row.get("output_features") if k_row else None
        w_loc = k_row.get("weights_location") if k_row else None

        overhead_cycles: float | None = None
        overhead_ratio: float | None = None
        k_fraction: float | None = None
        notes: str | None = None

        if k_row is None:
            layer_status = LAYER_STATUS_MISSING_KERNEL
            missing_kernel_count += 1
            unknown_count += 1
            all_kernel_cycles_valid = False
            notes = "Layer exists in full-model timings but has no isolated kernel estimate."
            if m_cyc is not None:
                known_model_layer_cycles_sum += m_cyc
            else:
                all_model_layer_cycles_valid = False

        elif m_row is None:
            layer_status = LAYER_STATUS_MISSING_MODEL
            missing_model_count += 1
            unknown_count += 1
            all_model_layer_cycles_valid = False
            notes = "Layer declared in kernel selections but not present in full-model timings."
            if k_cyc is not None:
                known_kernel_cycles_sum += k_cyc
            else:
                all_kernel_cycles_valid = False

        elif k_cyc is None:
            layer_status = LAYER_STATUS_KERNEL_UNKNOWN
            unknown_count += 1
            all_kernel_cycles_valid = False
            reason = k_row.get("reason", "unknown kernel cycles")
            notes = f"Kernel cycle estimate unknown: {reason}"
            if m_cyc is not None:
                known_model_layer_cycles_sum += m_cyc
            else:
                all_model_layer_cycles_valid = False

        elif m_cyc is None:
            layer_status = LAYER_STATUS_MODEL_UNKNOWN
            unknown_count += 1
            all_model_layer_cycles_valid = False
            notes = "Full-model cycle boundary is unexposed or null."
            known_kernel_cycles_sum += k_cyc

        elif k_unit is not None and m_unit is not None and k_unit != m_unit:
            layer_status = LAYER_STATUS_INCOMPATIBLE_UNITS
            unknown_count += 1
            all_kernel_cycles_valid = False
            all_model_layer_cycles_valid = False
            notes = f"Incompatible units: kernel is {k_unit!r}, model is {m_unit!r}. Cannot subtract cycles."

        else:
            # Matched layer
            layer_status = LAYER_STATUS_MATCHED
            matched_count += 1
            known_kernel_cycles_sum += k_cyc
            known_model_layer_cycles_sum += m_cyc

            overhead_cycles = m_cyc - k_cyc
            if m_cyc > 0:
                overhead_ratio = overhead_cycles / m_cyc
                k_fraction = k_cyc / m_cyc
            elif m_cyc == 0 and k_cyc == 0:
                overhead_ratio = 0.0
                k_fraction = 0.0
            else:
                # m_cyc == 0 but k_cyc > 0 (inconsistent / zero denominator)
                overhead_ratio = None
                k_fraction = None
                notes = "Model layer took 0 cycles but kernel estimate is positive."

        layer_joins.append(
            LayerTimingJoin(
                layer_name=lname,
                kernel_name=k_name,
                kernel_cycles=k_cyc,
                kernel_unit=k_unit,
                kernel_label=k_lbl,
                model_cycles=m_cyc,
                model_unit=m_unit,
                model_label=m_lbl,
                layer_status=layer_status,
                integration_overhead_cycles=overhead_cycles,
                integration_overhead_ratio=overhead_ratio,
                kernel_fraction_of_layer=k_fraction,
                input_features=in_feat,
                output_features=out_feat,
                weights_location=w_loc,
                notes=notes,
            )
        )

    # Reconcile Model-Wide Totals
    # Check unit consistency
    units_present = {lj.kernel_unit for lj in layer_joins if lj.kernel_unit} | {
        lj.model_unit for lj in layer_joins if lj.model_unit
    }
    primary_unit = next(iter(units_present)) if len(units_present) == 1 else None

    # Total kernel cycles
    total_kernel: float | None = None
    if (all_kernel_cycles_valid and kernel_dict) or (allow_lower_bound and known_kernel_cycles_sum > 0):
        total_kernel = known_kernel_cycles_sum

    # Total model layer cycles
    total_model_layers: float | None = None
    if (all_model_layer_cycles_valid and model_layers) or (allow_lower_bound and known_model_layer_cycles_sum > 0):
        total_model_layers = known_model_layer_cycles_sum

    # Integration overhead model-wide
    total_overhead: float | None = None
    total_overhead_ratio: float | None = None
    kernel_fraction_model: float | None = None
    unattributed_model: float | None = None

    if total_model_cycles is not None and total_model_layers is not None:
        unattributed_model = total_model_cycles - total_model_layers

    is_lower_bound = False
    if total_model_cycles is not None and total_kernel is not None:
        if len(units_present) > 1:
            # Cannot compare across units
            status = STATUS_REFUSED
            reason = f"Refused to calculate model-wide overhead: mixed units present {sorted(units_present)}."
        else:
            total_overhead = total_model_cycles - total_kernel
            if total_model_cycles > 0:
                total_overhead_ratio = total_overhead / total_model_cycles
                kernel_fraction_model = total_kernel / total_model_cycles
            elif total_model_cycles == 0 and total_kernel == 0:
                total_overhead_ratio = 0.0
                kernel_fraction_model = 0.0

            if not all_kernel_cycles_valid or not all_model_layer_cycles_valid:
                is_lower_bound = True

            status = STATUS_COMPLETED
            reason = None
            if total_overhead < 0:
                status = STATUS_INCONSISTENT
                reason = (
                    f"Inconsistent measurement: isolated kernel cycles sum ({total_kernel}) "
                    f"exceeds total model cycles ({total_model_cycles})."
                )
    else:
        status = STATUS_COMPLETED if matched_count > 0 else STATUS_REFUSED
        reason = "Total full-model cycles or total kernel cycles unknown."

    comp_label = f"{kernel_label} vs {model_label}"
    disclaimers = [DISCLAIMER_NO_E2E_PROMOTION, DISCLAIMER_NO_DEVICE]
    limitations: list[str] = []
    if is_mixed_label:
        limitations.append(
            f"Comparison joins estimated series ({kernel_label}) with measured series ({model_label}). "
            "Labels are kept distinct and not conflated."
        )
    if unknown_count > 0:
        limitations.append(
            f"{unknown_count} layer(s) have unknown/missing cycles or incompatible units; missing side reported as unknown."
        )

    return ModelTimingJoin(
        schema_version=SCHEMA_VERSION,
        timestamp_utc=timestamp_utc,
        status=status,
        reason=reason,
        comparison_label=comp_label,
        kernel_label=kernel_label,
        model_label=model_label,
        is_mixed_label=is_mixed_label,
        unit=primary_unit,
        total_kernel_cycles=total_kernel,
        total_model_cycles=total_model_cycles,
        total_model_layer_cycles=total_model_layers,
        total_integration_overhead_cycles=total_overhead,
        total_integration_overhead_ratio=total_overhead_ratio,
        kernel_fraction_of_model=kernel_fraction_model,
        unattributed_model_overhead_cycles=unattributed_model,
        layer_joins=layer_joins,
        matched_layer_count=matched_count,
        missing_kernel_count=missing_kernel_count,
        missing_model_count=missing_model_count,
        unknown_count=unknown_count,
        allow_lower_bound=allow_lower_bound,
        is_lower_bound=is_lower_bound,
        promotes_isolated_win_as_e2e=False,
        disclaimers=disclaimers,
        limitations=limitations,
    )


def analyze_disappearing_gains(
    *,
    baseline_kernel_cycles: float,
    optimized_kernel_cycles: float,
    baseline_model_cycles: float,
    optimized_model_cycles: float,
    baseline_layer_overhead_cycles: float = 0.0,
    optimized_layer_overhead_cycles: float = 0.0,
    claim_e2e_from_isolated: bool = False,
) -> DisappearingGainsReport:
    """Evaluate whether an isolated kernel speedup translated to real end-to-end model speedup.

    Gate requirement for R112:
    - Exposes disappearing kernel gains caused by Amdahl's Law and integration overhead.
    - Strictly forbids promoting isolated kernel speedups as end-to-end results.
    """
    if claim_e2e_from_isolated:
        raise ForbiddenPromotionError(
            "Forbidden by R112 Gate: Cannot promote isolated kernel win as end-to-end result without full-model proof."
        )

    b_k = _validate_numeric_cycle("baseline_kernel_cycles", baseline_kernel_cycles, allow_none=False)
    o_k = _validate_numeric_cycle("optimized_kernel_cycles", optimized_kernel_cycles, allow_none=False)
    b_m = _validate_numeric_cycle("baseline_model_cycles", baseline_model_cycles, allow_none=False)
    o_m = _validate_numeric_cycle("optimized_model_cycles", optimized_model_cycles, allow_none=False)
    b_lo = _validate_numeric_cycle(
        "baseline_layer_overhead_cycles", baseline_layer_overhead_cycles, allow_none=False
    )
    o_lo = _validate_numeric_cycle(
        "optimized_layer_overhead_cycles", optimized_layer_overhead_cycles, allow_none=False
    )

    assert b_k is not None and o_k is not None and b_m is not None and o_m is not None
    assert b_lo is not None and o_lo is not None

    if o_k == 0:
        isolated_speedup = float("inf") if b_k > 0 else 1.0
    else:
        isolated_speedup = b_k / o_k

    if o_m == 0:
        realized_speedup = float("inf") if b_m > 0 else 1.0
    else:
        realized_speedup = b_m / o_m

    # Kernel fraction of total baseline model
    f_k = (b_k / b_m) if b_m > 0 else 0.0

    # Theoretical Amdahl speedup
    if isolated_speedup == float("inf"):
        predicted_amdahl = 1.0 / (1.0 - f_k) if f_k < 1.0 else float("inf")
    elif isolated_speedup > 0:
        predicted_amdahl = 1.0 / ((1.0 - f_k) + (f_k / isolated_speedup))
    else:
        predicted_amdahl = 1.0

    # Integration overheads: everything in model outside the isolated kernel MACs
    b_overhead = b_m - b_k
    o_overhead = o_m - o_k
    overhead_growth = o_overhead - b_overhead

    # Determine if gains disappeared:
    # 1. Kernel had substantial isolated win (> 5% speedup), but realized speedup <= 1.0 (slowdown or no gain)
    # 2. Or realized speedup is less than half of predicted Amdahl speedup due to overhead inflation
    gains_disappeared = False
    notes: list[str] = []

    if isolated_speedup > 1.05 and realized_speedup <= 1.0:
        gains_disappeared = True
        notes.append(
            f"Disappearing gains detected: isolated kernel achieved {isolated_speedup:.2f}x speedup, "
            f"but realized model speedup is {realized_speedup:.4f}x (no net gain or net slowdown)."
        )
    elif isolated_speedup > 1.10 and realized_speedup < (1.0 + (predicted_amdahl - 1.0) * 0.25):
        gains_disappeared = True
        notes.append(
            f"Disappearing gains detected: integration overhead increased by {overhead_growth:.1f} cycles, "
            f"eroding predicted Amdahl speedup ({predicted_amdahl:.3f}x) down to {realized_speedup:.3f}x."
        )

    if overhead_growth > 0:
        notes.append(
            f"Integration overhead grew from {b_overhead:.1f} to {o_overhead:.1f} cycles "
            f"(+{overhead_growth:.1f} cycles), consuming kernel savings."
        )

    if f_k < 0.25:
        notes.append(
            f"Kernel fraction of baseline model is only {f_k * 100:.1f}%. By Amdahl's Law, "
            f"even an infinite kernel speedup caps model speedup at {1.0 / (1.0 - f_k):.2f}x."
        )

    status_summary = (
        "disappearing_gains_confirmed"
        if gains_disappeared
        else ("realized_speedup_observed" if realized_speedup > 1.0 else "no_gain")
    )

    return DisappearingGainsReport(
        schema_version=SCHEMA_VERSION,
        timestamp_utc=datetime.now(UTC).isoformat(),
        baseline_kernel_cycles=b_k,
        optimized_kernel_cycles=o_k,
        isolated_kernel_speedup=isolated_speedup,
        baseline_model_cycles=b_m,
        optimized_model_cycles=o_m,
        realized_e2e_speedup=realized_speedup,
        predicted_amdahl_speedup=predicted_amdahl,
        kernel_fraction_of_baseline=f_k,
        baseline_integration_overhead_cycles=b_overhead,
        optimized_integration_overhead_cycles=o_overhead,
        integration_overhead_growth_cycles=overhead_growth,
        gains_disappeared=gains_disappeared,
        promotes_isolated_win_as_e2e=False,
        status_summary=status_summary,
        notes=notes,
    )


CSV_COLUMNS = [
    "layer_name",
    "kernel_name",
    "kernel_cycles",
    "kernel_unit",
    "kernel_label",
    "model_cycles",
    "model_unit",
    "model_label",
    "layer_status",
    "integration_overhead_cycles",
    "integration_overhead_ratio",
    "kernel_fraction_of_layer",
    "input_features",
    "output_features",
    "weights_location",
    "notes",
]


def report_to_csv(join_report: ModelTimingJoin) -> str:
    """Format join report as CSV. Null/unknown values are written as empty cells."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(CSV_COLUMNS)
    for lj in join_report.layer_joins:
        writer.writerow(
            [
                lj.layer_name,
                lj.kernel_name or "",
                f"{lj.kernel_cycles:.3f}" if lj.kernel_cycles is not None else "",
                lj.kernel_unit or "",
                lj.kernel_label or "",
                f"{lj.model_cycles:.3f}" if lj.model_cycles is not None else "",
                lj.model_unit or "",
                lj.model_label or "",
                lj.layer_status,
                (
                    f"{lj.integration_overhead_cycles:.3f}"
                    if lj.integration_overhead_cycles is not None
                    else ""
                ),
                (
                    f"{lj.integration_overhead_ratio:.6f}"
                    if lj.integration_overhead_ratio is not None
                    else ""
                ),
                (
                    f"{lj.kernel_fraction_of_layer:.6f}"
                    if lj.kernel_fraction_of_layer is not None
                    else ""
                ),
                lj.input_features if lj.input_features is not None else "",
                lj.output_features if lj.output_features is not None else "",
                lj.weights_location or "",
                lj.notes or "",
            ]
        )
    return output.getvalue()


def _load_json_file(file_path: Path | str) -> Any:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for R112 kernel versus in-model comparison."""
    parser = argparse.ArgumentParser(
        description="R112 Kernel vs In-Model Timing Comparison [host]."
    )
    parser.add_argument(
        "--kernel",
        required=False,
        help="Path to R44 kernel cycle report JSON or layers JSON",
    )
    parser.add_argument(
        "--model",
        required=False,
        help="Path to R111 full-model CEmu timing artifact JSON",
    )
    parser.add_argument(
        "--format",
        choices=["json", "csv"],
        default="json",
        help="Output format (default json)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write report (defaults to stdout)",
    )
    parser.add_argument(
        "--refuse-mixed-labels",
        action="store_true",
        help="Strictly refuse to compare series with different labels",
    )
    parser.add_argument(
        "--allow-lower-bound",
        action="store_true",
        help="Allow lower-bound totals when some layers are unknown",
    )
    parser.add_argument(
        "--check-disappearing-gains",
        action="store_true",
        help="Run toy disappearing gains demonstration",
    )

    args = parser.parse_args(argv)

    try:
        if args.check_disappearing_gains:
            # Run demonstration of disappearing gains gate
            demo = analyze_disappearing_gains(
                baseline_kernel_cycles=1000.0,
                optimized_kernel_cycles=200.0,
                baseline_model_cycles=10000.0,
                optimized_model_cycles=10100.0,
                baseline_layer_overhead_cycles=500.0,
                optimized_layer_overhead_cycles=1400.0,
            )
            out_str = json.dumps(demo.to_dict(), indent=2)
            if args.output:
                Path(args.output).write_text(out_str, encoding="utf-8")
            else:
                print(out_str)
            return 0

        if not args.kernel or not args.model:
            print("error: both --kernel and --model are required (or use --check-disappearing-gains)", file=sys.stderr)
            return 2

        kernel_data = _load_json_file(args.kernel)
        model_data = _load_json_file(args.model)

        # If kernel_data is raw layers array, generate R44 report first
        if isinstance(kernel_data, list) and kernel_data and "input_features" in kernel_data[0]:
            selections = [
                LayerKernelSelection(
                    layer_name=item["layer_name"],
                    kernel_name=item["kernel_name"],
                    input_features=item["input_features"],
                    output_features=item["output_features"],
                    weights_location=item.get("weights_location", "ram"),
                )
                for item in kernel_data
            ]
            kernel_data = build_kernel_cycle_report(selections, allow_lower_bound=args.allow_lower_bound)

        report = join_kernel_and_model_timings(
            kernel_input=kernel_data,
            model_input=model_data,
            refuse_mixed_labels=args.refuse_mixed_labels,
            allow_lower_bound=args.allow_lower_bound,
        )

        if args.format == "csv":
            out_str = report_to_csv(report)
        else:
            out_str = json.dumps(report.to_dict(), indent=2)

        if args.output:
            Path(args.output).write_text(out_str, encoding="utf-8")
        else:
            print(out_str)
        return 0

    except LabelMixingRefusedError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
