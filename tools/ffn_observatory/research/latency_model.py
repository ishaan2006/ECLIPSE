"""R114 reply latency model: per-step target-cycle latency summing overheads and step costs [host].

Sums setup (startup), evaluator, transfer, and termination overheads with heterogeneous
per-step token cycles (base model, constrained decoding, fallback decoding, slot-token overhead).
Labels measured components from R111 as [CEmu-standin-rom] and estimated components as [ESTIMATE].
Enforces reconciliation: unknown components yield an unknown total unless a lower bound is requested.
Specifies target clock rate (e.g. 48 MHz) and ensures host wall time is never mistaken for target cycle time.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

FEATURE_ID = "R114"
SCHEMA_VERSION = "ffn_latency_model_v1"

LABEL_MEASURED = "[CEmu-standin-rom]"
LABEL_ESTIMATE = "[ESTIMATE]"
VALID_LABELS = (LABEL_MEASURED, LABEL_ESTIMATE)
FORBIDDEN_LABELS = ("[device]", "device")

DEFAULT_TARGET_CLOCK_HZ = 48_000_000  # 48 MHz eZ80 CPU clock on TI-84 Plus CE
DEFAULT_CLOCK_UNIT = "cpu_cycles_48mhz"

HOST_WALL_TIME_DISCLAIMER = (
    "Host execution wall time is host-side profiler/runner overhead, NOT target calculator cycle time. "
    "Target latency is derived strictly from target CPU cycles and target clock frequency."
)


def _check_non_negative_int(name: str, value: Any) -> int | None:
    """Validate a non-negative integer cycle count; None represents an unknown/missing count."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_label(name: str, label: str) -> str:
    """Validate component result label, strictly rejecting device claims."""
    if not isinstance(label, str):
        raise TypeError(f"{name} label must be a string, got {type(label).__name__}")
    if any(forbidden in label.lower() for forbidden in FORBIDDEN_LABELS):
        raise ValueError(
            f"{name} label {label!r} references forbidden [device]; "
            "no physical calculator hardware is attached."
        )
    if label not in VALID_LABELS:
        raise ValueError(f"{name} label must be one of {VALID_LABELS}, got {label!r}")
    return label


@dataclass(frozen=True)
class OverheadCost:
    """Explicit overhead cycle cost for reply lifecycle phases."""

    name: str
    cycles: int | None
    label: str = LABEL_ESTIMATE
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("OverheadCost name must be a non-empty string")
        _check_non_negative_int(f"OverheadCost({self.name}).cycles", self.cycles)
        _check_label(f"OverheadCost({self.name})", self.label)


@dataclass(frozen=True)
class StepCost:
    """Heterogeneous cycle cost components for a single generation step."""

    step_id: str
    base_token_cycles: int | None
    base_token_label: str = LABEL_ESTIMATE
    constrained_cycles: int | None = 0
    constrained_label: str = LABEL_ESTIMATE
    fallback_cycles: int | None = 0
    fallback_label: str = LABEL_ESTIMATE
    slot_token_cycles: int | None = 0
    slot_token_label: str = LABEL_ESTIMATE
    extra_step_cycles: int | None = 0
    extra_step_label: str = LABEL_ESTIMATE
    token_id: int | None = None
    token_text: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("StepCost step_id must be a non-empty string")
        _check_non_negative_int(f"Step({self.step_id}).base_token_cycles", self.base_token_cycles)
        _check_non_negative_int(f"Step({self.step_id}).constrained_cycles", self.constrained_cycles)
        _check_non_negative_int(f"Step({self.step_id}).fallback_cycles", self.fallback_cycles)
        _check_non_negative_int(f"Step({self.step_id}).slot_token_cycles", self.slot_token_cycles)
        _check_non_negative_int(f"Step({self.step_id}).extra_step_cycles", self.extra_step_cycles)

        _check_label(f"Step({self.step_id}).base_token_label", self.base_token_label)
        _check_label(f"Step({self.step_id}).constrained_label", self.constrained_label)
        _check_label(f"Step({self.step_id}).fallback_label", self.fallback_label)
        _check_label(f"Step({self.step_id}).slot_token_label", self.slot_token_label)
        _check_label(f"Step({self.step_id}).extra_step_label", self.extra_step_label)

    @property
    def components(self) -> dict[str, tuple[int | None, str]]:
        return {
            "base_token": (self.base_token_cycles, self.base_token_label),
            "constrained": (self.constrained_cycles, self.constrained_label),
            "fallback": (self.fallback_cycles, self.fallback_label),
            "slot_token": (self.slot_token_cycles, self.slot_token_label),
            "extra_step": (self.extra_step_cycles, self.extra_step_label),
        }

    def has_missing_components(self) -> bool:
        return any(cycles is None for cycles, _ in self.components.values())

    def total_cycles(self, allow_lower_bound: bool = False) -> int | None:
        if self.has_missing_components() and not allow_lower_bound:
            return None
        return sum(cycles for cycles, _ in self.components.values() if cycles is not None)

    def effective_label(self) -> str:
        active_labels = [label for cycles, label in self.components.values() if cycles is not None]
        if not active_labels:
            return LABEL_ESTIMATE
        if all(label == LABEL_MEASURED for label in active_labels):
            return LABEL_MEASURED
        return LABEL_ESTIMATE


@dataclass(frozen=True)
class SlotTokenAdjustment:
    """Metadata describing token count changes and evaluator overhead from slot token rewrites (R70)."""

    original_token_count: int
    rewritten_token_count: int
    token_savings: int
    evaluator_cycles: int | None = None
    evaluator_label: str = LABEL_ESTIMATE
    description: str = ""

    def __post_init__(self) -> None:
        _check_non_negative_int("original_token_count", self.original_token_count)
        _check_non_negative_int("rewritten_token_count", self.rewritten_token_count)
        if not isinstance(self.token_savings, int) or isinstance(self.token_savings, bool):
            raise TypeError("token_savings must be an integer")
        if self.evaluator_cycles is not None:
            _check_non_negative_int("evaluator_cycles", self.evaluator_cycles)
            _check_label("evaluator_label", self.evaluator_label)


def apply_slot_token_rewrite(
    steps: Sequence[StepCost],
    slot_preview: Mapping[str, Any],
    *,
    evaluator_cycles: int | None = None,
    evaluator_label: str = LABEL_ESTIMATE,
) -> tuple[list[StepCost], SlotTokenAdjustment, OverheadCost]:
    """Adjust step costs according to an R70 slot-token rewrite preview."""
    orig_len = slot_preview.get("original_token_length")
    rewrite_len = slot_preview.get("rewrite_token_length_including_overhead")
    token_savings = slot_preview.get("token_savings")

    if not isinstance(orig_len, int) or not isinstance(rewrite_len, int):
        raise TypeError("slot_preview must include integer original_token_length and rewrite_token_length_including_overhead")

    if token_savings is None:
        token_savings = orig_len - rewrite_len

    # Adjust steps count: if rewritten length is shorter, retain rewrite_len steps.
    # If longer, replicate the average or last step cost for extra steps.
    adjusted_steps: list[StepCost] = []
    if len(steps) >= rewrite_len:
        adjusted_steps = list(steps[:rewrite_len])
    else:
        adjusted_steps = list(steps)
        template_step = steps[-1] if steps else StepCost("synth_slot_step", base_token_cycles=None)
        for i in range(len(steps), rewrite_len):
            adjusted_steps.append(
                StepCost(
                    step_id=f"slot_overhead_step_{i}",
                    base_token_cycles=template_step.base_token_cycles,
                    base_token_label=template_step.base_token_label,
                    constrained_cycles=0,
                    fallback_cycles=0,
                    slot_token_cycles=template_step.slot_token_cycles,
                    notes="Synthesized step for slot overhead tokens",
                )
            )

    adj = SlotTokenAdjustment(
        original_token_count=orig_len,
        rewritten_token_count=rewrite_len,
        token_savings=token_savings,
        evaluator_cycles=evaluator_cycles,
        evaluator_label=evaluator_label,
        description=f"R70 rewrite status={slot_preview.get('status', 'unknown')}",
    )
    evaluator_cost = OverheadCost("evaluator", cycles=evaluator_cycles, label=evaluator_label, description="Slot expression evaluation")
    return adjusted_steps, adj, evaluator_cost


@dataclass
class ReplyLatencyModel:
    """Per-reply target-cycle latency estimator summing overheads and step costs."""

    setup: OverheadCost
    evaluator: OverheadCost
    transfer: OverheadCost
    termination: OverheadCost
    steps: Sequence[StepCost]
    target_clock_hz: int | float = DEFAULT_TARGET_CLOCK_HZ
    clock_unit: str = DEFAULT_CLOCK_UNIT
    observed_total_cycles: int | None = None
    host_wall_time_seconds: float | None = None
    slot_token_adjustment: SlotTokenAdjustment | None = None
    allow_lower_bound: bool = False

    def __post_init__(self) -> None:
        # Validate startup / setup is present (startup must not be omitted)
        if not isinstance(self.setup, OverheadCost):
            raise TypeError("setup must be an OverheadCost instance (startup is not omitted)")
        if not isinstance(self.evaluator, OverheadCost):
            raise TypeError("evaluator must be an OverheadCost instance")
        if not isinstance(self.transfer, OverheadCost):
            raise TypeError("transfer must be an OverheadCost instance")
        if not isinstance(self.termination, OverheadCost):
            raise TypeError("termination must be an OverheadCost instance")

        # Validate clock frequency
        if isinstance(self.target_clock_hz, bool) or not isinstance(self.target_clock_hz, (int, float)):
            raise TypeError(f"target_clock_hz must be numeric, got {type(self.target_clock_hz).__name__}")
        if not math.isfinite(self.target_clock_hz) or self.target_clock_hz <= 0:
            raise ValueError(f"target_clock_hz must be a positive finite number, got {self.target_clock_hz}")

        # Validate clock unit
        if not isinstance(self.clock_unit, str) or not self.clock_unit.strip():
            raise ValueError("clock_unit must be a non-empty string")

        # Validate unique step IDs
        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Step IDs must be unique within a reply")

        # Validate observed total cycles if present
        if self.observed_total_cycles is not None:
            _check_non_negative_int("observed_total_cycles", self.observed_total_cycles)

        # Validate host wall time if present
        if self.host_wall_time_seconds is not None:
            if isinstance(self.host_wall_time_seconds, bool) or not isinstance(self.host_wall_time_seconds, (int, float)):
                raise TypeError(f"host_wall_time_seconds must be numeric, got {type(self.host_wall_time_seconds).__name__}")
            if not math.isfinite(self.host_wall_time_seconds) or self.host_wall_time_seconds < 0:
                raise ValueError(f"host_wall_time_seconds must be non-negative, got {self.host_wall_time_seconds}")

    def evaluate(self) -> dict[str, Any]:
        """Compute the reconciled latency model output."""
        unknown_components: list[str] = []

        # Check overhead components
        for oh in (self.setup, self.evaluator, self.transfer, self.termination):
            if oh.cycles is None:
                unknown_components.append(f"overhead.{oh.name}")

        # Check step components
        for step in self.steps:
            for comp_name, (cycles, _) in step.components.items():
                if cycles is None:
                    unknown_components.append(f"step[{step.step_id}].{comp_name}")

        has_missing = len(unknown_components) > 0

        # Sum overheads
        overhead_sum: int | None
        if any(oh.cycles is None for oh in (self.setup, self.evaluator, self.transfer, self.termination)):
            if self.allow_lower_bound:
                overhead_sum = sum(oh.cycles for oh in (self.setup, self.evaluator, self.transfer, self.termination) if oh.cycles is not None)
            else:
                overhead_sum = None
        else:
            overhead_sum = (
                (self.setup.cycles or 0)
                + (self.evaluator.cycles or 0)
                + (self.transfer.cycles or 0)
                + (self.termination.cycles or 0)
            )

        # Step component totals
        def _sum_step_comp(getter: Any) -> int | None:
            vals = [getter(step) for step in self.steps]
            if any(v is None for v in vals):
                if self.allow_lower_bound:
                    return sum(v for v in vals if v is not None)
                return None
            return sum(v for v in vals if v is not None)

        total_base_token = _sum_step_comp(lambda s: s.base_token_cycles)
        total_constrained = _sum_step_comp(lambda s: s.constrained_cycles)
        total_fallback = _sum_step_comp(lambda s: s.fallback_cycles)
        total_slot_token = _sum_step_comp(lambda s: s.slot_token_cycles)
        total_extra_step = _sum_step_comp(lambda s: s.extra_step_cycles)

        total_step_cycles: int | None
        if any(step.total_cycles(self.allow_lower_bound) is None for step in self.steps):
            total_step_cycles = None
        else:
            total_step_cycles = sum(step.total_cycles(self.allow_lower_bound) or 0 for step in self.steps)

        # Overall total cycles
        total_cycles: int | None
        status: str
        if has_missing:
            if not self.allow_lower_bound:
                total_cycles = None
                status = "unknown"
            else:
                known_overhead = sum(oh.cycles for oh in (self.setup, self.evaluator, self.transfer, self.termination) if oh.cycles is not None)
                known_steps = sum(step.total_cycles(allow_lower_bound=True) or 0 for step in self.steps)
                total_cycles = known_overhead + known_steps
                status = "lower_bound"
        else:
            assert overhead_sum is not None
            assert total_step_cycles is not None
            total_cycles = overhead_sum + total_step_cycles
            status = "reconciled"

        # Reconciliation check
        reconciled = False
        unattributed_overhead: int | None = None
        overhead_ratio: float | None = None
        reconciliation_notes: str | None = None

        if total_cycles is not None:
            if self.observed_total_cycles is not None:
                unattributed_overhead = self.observed_total_cycles - total_cycles
                if self.observed_total_cycles > 0:
                    overhead_ratio = unattributed_overhead / self.observed_total_cycles
                else:
                    overhead_ratio = 0.0

                if self.observed_total_cycles < total_cycles:
                    reconciled = False
                    reconciliation_notes = (
                        f"Inconsistency: observed_total_cycles ({self.observed_total_cycles}) "
                        f"is less than modeled sum of parts ({total_cycles})."
                    )
                else:
                    reconciled = True
                    reconciliation_notes = (
                        f"Observed total reconciles with {unattributed_overhead} unattributed overhead cycles "
                        f"({overhead_ratio * 100:.2f}%)."
                    )
            else:
                reconciled = not has_missing
                unattributed_overhead = 0
                overhead_ratio = 0.0
                reconciliation_notes = "Component sum reconciles exactly with no unattributed overhead."
        else:
            reconciled = False
            reconciliation_notes = (
                f"Total cannot be reconciled because {len(unknown_components)} component(s) are unknown. "
                "Specify allow_lower_bound=True to obtain a lower bound."
            )

        # Determine effective label
        all_labels: list[str] = []
        for oh in (self.setup, self.evaluator, self.transfer, self.termination):
            if oh.cycles is not None:
                all_labels.append(oh.label)
        for step in self.steps:
            for cycles, label in step.components.values():
                if cycles is not None:
                    all_labels.append(label)

        if not all_labels:
            effective_label = LABEL_ESTIMATE
        elif all(lbl == LABEL_MEASURED for lbl in all_labels):
            effective_label = LABEL_MEASURED
        else:
            effective_label = LABEL_ESTIMATE

        if self.allow_lower_bound and has_missing:
            effective_label = f"{effective_label} lower bound"

        # Latency conversions (target clock cycles -> target seconds/ms)
        target_latency_seconds: float | None = None
        target_latency_ms: float | None = None
        if total_cycles is not None:
            target_latency_seconds = total_cycles / self.target_clock_hz
            target_latency_ms = target_latency_seconds * 1000.0

        # Construct result payload
        return {
            "schema_version": SCHEMA_VERSION,
            "feature": FEATURE_ID,
            "result_label": effective_label,
            "status": status,
            "target_clock_hz": self.target_clock_hz,
            "clock_unit": self.clock_unit,
            "total_cycles": total_cycles,
            "total_latency_seconds": target_latency_seconds,
            "total_latency_ms": target_latency_ms,
            "is_lower_bound": self.allow_lower_bound and has_missing,
            "summary": {
                "setup_cycles": self.setup.cycles,
                "evaluator_cycles": self.evaluator.cycles,
                "transfer_cycles": self.transfer.cycles,
                "termination_cycles": self.termination.cycles,
                "total_overhead_cycles": overhead_sum,
                "step_count": len(self.steps),
                "total_step_cycles": total_step_cycles,
                "total_base_token_cycles": total_base_token,
                "total_constrained_cycles": total_constrained,
                "total_fallback_cycles": total_fallback,
                "total_slot_token_cycles": total_slot_token,
                "total_extra_step_cycles": total_extra_step,
            },
            "reconciliation": {
                "reconciled": reconciled,
                "sum_of_components_cycles": total_cycles,
                "observed_total_cycles": self.observed_total_cycles,
                "unattributed_overhead_cycles": unattributed_overhead,
                "overhead_ratio": overhead_ratio,
                "has_missing_components": has_missing,
                "unknown_components": unknown_components,
                "notes": reconciliation_notes,
            },
            "overheads": {
                "setup": asdict(self.setup),
                "evaluator": asdict(self.evaluator),
                "transfer": asdict(self.transfer),
                "termination": asdict(self.termination),
            },
            "steps": [
                {
                    "step_id": s.step_id,
                    "token_id": s.token_id,
                    "token_text": s.token_text,
                    "base_token_cycles": s.base_token_cycles,
                    "base_token_label": s.base_token_label,
                    "constrained_cycles": s.constrained_cycles,
                    "constrained_label": s.constrained_label,
                    "fallback_cycles": s.fallback_cycles,
                    "fallback_label": s.fallback_label,
                    "slot_token_cycles": s.slot_token_cycles,
                    "slot_token_label": s.slot_token_label,
                    "extra_step_cycles": s.extra_step_cycles,
                    "extra_step_label": s.extra_step_label,
                    "step_total_cycles": s.total_cycles(self.allow_lower_bound),
                    "step_label": s.effective_label(),
                    "notes": s.notes,
                }
                for s in self.steps
            ],
            "slot_token_adjustment": asdict(self.slot_token_adjustment) if self.slot_token_adjustment else None,
            "host_wall_time_disclaimer": HOST_WALL_TIME_DISCLAIMER,
            "host_wall_time_seconds": self.host_wall_time_seconds,
        }


def parse_latency_model_input(payload: Mapping[str, Any], allow_lower_bound_flag: bool = False) -> ReplyLatencyModel:
    """Parse JSON or dict input into a validated ReplyLatencyModel."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"input payload must be a mapping/dict, got {type(payload).__name__}")

    # Overhead parsing helper
    def _parse_overhead(key: str, default_desc: str) -> OverheadCost:
        raw = payload.get(key)
        if raw is None:
            # Startup / setup must not be silently omitted as zero
            return OverheadCost(key, cycles=None, label=LABEL_ESTIMATE, description=f"{default_desc} (omitted)")
        if isinstance(raw, int) and not isinstance(raw, bool):
            return OverheadCost(key, cycles=raw, label=LABEL_ESTIMATE, description=default_desc)
        if isinstance(raw, dict):
            return OverheadCost(
                name=raw.get("name", key),
                cycles=raw.get("cycles"),
                label=raw.get("label", LABEL_ESTIMATE),
                description=raw.get("description", default_desc),
            )
        raise TypeError(f"Invalid overhead format for {key}: {raw!r}")

    setup = _parse_overhead("setup", "Program initialization and prompt ingestion")
    evaluator = _parse_overhead("evaluator", "Calculator expression/slot evaluator")
    transfer = _parse_overhead("transfer", "Result and screen buffer transfer")
    termination = _parse_overhead("termination", "Cleanup and OS exit")

    # Parse steps
    raw_steps = payload.get("steps", [])
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
        raise TypeError(f"steps must be a list/sequence of step objects, got {type(raw_steps).__name__}")

    steps: list[StepCost] = []
    for i, s_item in enumerate(raw_steps):
        if not isinstance(s_item, dict):
            raise TypeError(f"steps[{i}] must be a dict, got {type(s_item).__name__}")
        step_id = s_item.get("step_id", f"step_{i}")
        steps.append(
            StepCost(
                step_id=step_id,
                base_token_cycles=s_item.get("base_token_cycles"),
                base_token_label=s_item.get("base_token_label", LABEL_ESTIMATE),
                constrained_cycles=s_item.get("constrained_cycles", 0),
                constrained_label=s_item.get("constrained_label", LABEL_ESTIMATE),
                fallback_cycles=s_item.get("fallback_cycles", 0),
                fallback_label=s_item.get("fallback_label", LABEL_ESTIMATE),
                slot_token_cycles=s_item.get("slot_token_cycles", 0),
                slot_token_label=s_item.get("slot_token_label", LABEL_ESTIMATE),
                extra_step_cycles=s_item.get("extra_step_cycles", 0),
                extra_step_label=s_item.get("extra_step_label", LABEL_ESTIMATE),
                token_id=s_item.get("token_id"),
                token_text=s_item.get("token_text"),
                notes=s_item.get("notes", ""),
            )
        )

    # Optional slot token adjustment
    raw_slot = payload.get("slot_token_adjustment")
    slot_adj: SlotTokenAdjustment | None = None
    if isinstance(raw_slot, dict):
        slot_adj = SlotTokenAdjustment(
            original_token_count=raw_slot["original_token_count"],
            rewritten_token_count=raw_slot["rewritten_token_count"],
            token_savings=raw_slot["token_savings"],
            evaluator_cycles=raw_slot.get("evaluator_cycles"),
            evaluator_label=raw_slot.get("evaluator_label", LABEL_ESTIMATE),
            description=raw_slot.get("description", ""),
        )

    target_clock_hz = payload.get("target_clock_hz", DEFAULT_TARGET_CLOCK_HZ)
    clock_unit = payload.get("clock_unit", DEFAULT_CLOCK_UNIT)
    observed_total_cycles = payload.get("observed_total_cycles")
    host_wall_time_seconds = payload.get("host_wall_time_seconds")
    allow_lower_bound = bool(payload.get("allow_lower_bound", False) or allow_lower_bound_flag)

    return ReplyLatencyModel(
        setup=setup,
        evaluator=evaluator,
        transfer=transfer,
        termination=termination,
        steps=steps,
        target_clock_hz=target_clock_hz,
        clock_unit=clock_unit,
        observed_total_cycles=observed_total_cycles,
        host_wall_time_seconds=host_wall_time_seconds,
        slot_token_adjustment=slot_adj,
        allow_lower_bound=allow_lower_bound,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for R114 reply latency model."""
    parser = argparse.ArgumentParser(description="R114 reply latency model [host].")
    parser.add_argument("--input", required=True, help="Path to input JSON specification")
    parser.add_argument("--output", help="Path to write output JSON report (default stdout)")
    parser.add_argument("--allow-lower-bound", action="store_true", help="Allow summing known components as lower bound")
    parser.add_argument("--target-clock-hz", type=float, help="Override target clock frequency in Hz (default 48000000)")

    args = parser.parse_args(argv)

    try:
        with open(args.input, encoding="utf-8") as f:
            data = json.load(f)

        if args.target_clock_hz is not None:
            data["target_clock_hz"] = args.target_clock_hz

        model = parse_latency_model_input(data, allow_lower_bound_flag=args.allow_lower_bound)
        result = model.evaluate()

        output_json = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output_json + "\n")
        else:
            print(output_json)
        return 0

    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
