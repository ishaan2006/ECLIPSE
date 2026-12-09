"""R62 constrained-step work counts and revisioned cost estimates [host, ESTIMATE].

Inputs are explicit work traces. Candidate head rows are sets actually evaluated at
each step, so shared rows are charged once per step. Grammar and fallback work are
separate counts; unknown kernels propagate to the estimated total as unknown.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from compiler.estimate_kernel_cycles import ESTIMATOR_REVISION
from tools.ffn_observatory.research.kernel_cycles import (
    ESTIMATE_LABEL,
    LayerKernelSelection,
    estimate_layer_kernel_cycles,
)

R62_REVISION = "r62-constrained-step-cost-v1"


def _count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (not bool), got {value!r}")
    return value


@dataclass(frozen=True)
class ConstrainedStepWork:
    step_id: str
    class_head_candidate_rows: frozenset[int]
    token_head_candidate_rows: frozenset[int]
    grammar_operations: int
    fallback_work: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id:
            raise ValueError("step_id must be a non-empty string")
        for field_name in ("class_head_candidate_rows", "token_head_candidate_rows"):
            rows = getattr(self, field_name)
            if not isinstance(rows, frozenset):
                raise TypeError(f"{field_name} must be a frozenset of unique row IDs")
            if any(isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in rows):
                raise ValueError(f"{field_name} must contain non-negative integer row IDs")
        _count("grammar_operations", self.grammar_operations)
        _count("fallback_work", self.fallback_work)


@dataclass(frozen=True)
class WorkRates:
    class_head_cycles_per_row: float
    token_head_cycles_per_row: float
    grammar_cycles_per_operation: float
    fallback_cycles_per_unit: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")


def count_work(steps: Sequence[ConstrainedStepWork]) -> dict:
    if not steps:
        raise ValueError("at least one constrained step is required")
    if len({step.step_id for step in steps}) != len(steps):
        raise ValueError("step_id values must be unique")
    per_step = [{
        "step_id": step.step_id,
        "unique_class_head_rows": len(step.class_head_candidate_rows),
        "unique_token_head_rows": len(step.token_head_candidate_rows),
        "grammar_operations": step.grammar_operations,
        "fallback_work": step.fallback_work,
    } for step in steps]
    return {
        "step_count": len(steps),
        "unique_class_head_rows": sum(item["unique_class_head_rows"] for item in per_step),
        "unique_token_head_rows": sum(item["unique_token_head_rows"] for item in per_step),
        "grammar_operations": sum(item["grammar_operations"] for item in per_step),
        "fallback_work": sum(item["fallback_work"] for item in per_step),
        "per_step": per_step,
    }


def estimate_constrained_cost(
    constrained_steps: Sequence[ConstrainedStepWork],
    baseline_steps: Sequence[ConstrainedStepWork],
    *,
    rates: WorkRates,
    class_kernel: LayerKernelSelection,
    token_kernel: LayerKernelSelection,
) -> dict:
    """Compare observed constrained work with an explicit unconstrained baseline trace."""
    constrained = count_work(constrained_steps)
    baseline = count_work(baseline_steps)
    kernel_estimates = [estimate_layer_kernel_cycles(class_kernel), estimate_layer_kernel_cycles(token_kernel)]

    def price(work: dict) -> tuple[float | None, str | None]:
        if any(estimate.cycles is None for estimate in kernel_estimates):
            missing = [estimate.reason for estimate in kernel_estimates if estimate.cycles is None]
            return None, "; ".join(missing)
        value = (
            work["unique_class_head_rows"] * rates.class_head_cycles_per_row
            + work["unique_token_head_rows"] * rates.token_head_cycles_per_row
            + work["grammar_operations"] * rates.grammar_cycles_per_operation
            + work["fallback_work"] * rates.fallback_cycles_per_unit
        )
        # Kernel estimates provide the revisioned model authority and ensure the selected kernels are supported.
        # Row-level rates are an explicit caller model and remain estimates, not measured per-row timings.
        return value, None

    constrained_cycles, constrained_unknown = price(constrained)
    baseline_cycles, baseline_unknown = price(baseline)
    saving = None if constrained_cycles is None or baseline_cycles is None else baseline_cycles - constrained_cycles
    return {
        "feature": "R62",
        "result_label": "[ESTIMATE]",
        "counter_revision": R62_REVISION,
        "estimator_revision": ESTIMATOR_REVISION,
        "estimator_label": ESTIMATE_LABEL,
        "constrained_work": constrained,
        "baseline_work": baseline,
        "work_saving": None if saving is None else {
            "class_head_rows": baseline["unique_class_head_rows"] - constrained["unique_class_head_rows"],
            "token_head_rows": baseline["unique_token_head_rows"] - constrained["unique_token_head_rows"],
            "grammar_operations": baseline["grammar_operations"] - constrained["grammar_operations"],
            "fallback_work": baseline["fallback_work"] - constrained["fallback_work"],
        },
        "constrained_estimated_cycles": constrained_cycles,
        "baseline_estimated_cycles": baseline_cycles,
        "estimated_cycle_saving": saving,
        "unit": "cpu_cycles_48mhz" if saving is not None else None,
        "unknown_reason": constrained_unknown or baseline_unknown,
        "kernel_models": [{
            "kernel_name": estimate.kernel_name,
            "cycles": estimate.cycles,
            "unit": estimate.unit,
            "label": estimate.label,
            "reason": estimate.reason,
        } for estimate in kernel_estimates],
        "assumptions": [
            "candidate row sets are actual rows evaluated, deduplicated within each step",
            "the baseline trace explicitly lists work for the same logical steps",
            "row and operation rates are caller supplied model assumptions",
            "excludes non-head full-model work and integration overhead",
            "savings remain estimates until confirmed by full-model timing",
        ],
    }


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict) or set(value) != {"constrained_steps", "baseline_steps", "rates", "class_kernel", "token_kernel"}:
        raise ValueError("input JSON must contain constrained_steps, baseline_steps, rates, class_kernel, token_kernel")
    def steps(key: str) -> list[ConstrainedStepWork]:
        result = []
        for index, item in enumerate(value[key]):
            if not isinstance(item, dict) or set(item) - {"step_id", "class_head_candidate_rows", "token_head_candidate_rows", "grammar_operations", "fallback_work"}:
                raise ValueError(f"{key}[{index}] has invalid fields")
            result.append(ConstrainedStepWork(
                step_id=item["step_id"],
                class_head_candidate_rows=frozenset(item["class_head_candidate_rows"]),
                token_head_candidate_rows=frozenset(item["token_head_candidate_rows"]),
                grammar_operations=item["grammar_operations"],
                fallback_work=item.get("fallback_work", 0),
            ))
        return result
    return {
        "constrained_steps": steps("constrained_steps"),
        "baseline_steps": steps("baseline_steps"),
        "rates": WorkRates(**value["rates"]),
        "class_kernel": LayerKernelSelection(**value["class_kernel"]),
        "token_kernel": LayerKernelSelection(**value["token_kernel"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R62 constrained step cost estimate [host, ESTIMATE].")
    parser.add_argument("--input", required=True, help="JSON work trace and estimator model")
    args = parser.parse_args(argv)
    try:
        inputs = _load(args.input)
        result = estimate_constrained_cost(**inputs)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
