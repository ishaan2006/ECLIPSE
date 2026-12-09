"""Interpret recorded per-neuron activation pipeline traces.

The inspector intentionally does not calculate missing stages. Trace producers
may record arbitrary adapter-specific stages using the descriptor fields below.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

STAGE3_SEQUENCE_EXPERT_STAGES = (
    "up_proj",
    "relu_squared",
    "top_k_selected",
    "masked",
    "rounded_pre_clamp",
    "clamped",
    "decoded_input",
)

_EXPECTED_STAGE3 = frozenset(STAGE3_SEQUENCE_EXPERT_STAGES)
STAGE3_INTEGER_EXPERT_STAGES = (
    "up_projection_accumulator",
    "relu_squared_pre_quantization",
    "quantized_uint8",
    "top_k_selected",
    "masked_uint8",
    "down_projection_input",
)
_EXPECTED_STAGE3_INTEGER = frozenset(STAGE3_INTEGER_EXPERT_STAGES)
STAGE2_GATED_STAGES = (
    "gate_proj",
    "up_proj",
    "gated_product",
)
_EXPECTED_STAGE2_GATED = frozenset(STAGE2_GATED_STAGES)


def _value_finite(raw: Any, decoded: Any) -> bool:
    """Return whether a recorded numeric field contains a non-finite value."""
    import math

    for value in (raw, decoded):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value):
            return False
    return True


def _descriptor(stage_id: str, recorded: Mapping[str, Any]) -> dict[str, Any]:
    raw = recorded.get("raw_value")
    decoded = recorded.get("decoded_value")
    item = {
        "stage_id": stage_id,
        "status": "available",
        "raw_value": raw,
        "decoded_value": decoded,
        "dtype": recorded.get("dtype"),
        "scale": recorded.get("scale"),
        "zero_point": recorded.get("zero_point"),
        "limits": recorded.get("limits"),
        "selected": recorded.get("selected"),
        "mask_decision": recorded.get("mask_decision"),
    }
    if not _value_finite(raw, decoded):
        item["diagnostics"] = ["nonfinite"]
    return item


def inspect_pipeline(
    stage_traces: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    adapter_id: str = "stage3_sequence",
    bank_kind: str = "routed",
    epsilon: float = 0.0,
    supported_stages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build an ordered, recorded-only pipeline view for one bank/neuron.

    ``stage_traces`` maps stage IDs to recorded descriptors (or is a sequence
    of descriptors). Missing and unsupported stages have explicit unavailable
    states. Values are never reconstructed from neighboring pipeline stages.
    """
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon < 0:
        raise ValueError("epsilon must be a nonnegative number")
    if isinstance(stage_traces, Mapping):
        recorded = dict(stage_traces)
    else:
        recorded = {}
        for entry in stage_traces:
            stage_id = entry.get("stage_id")
            if not isinstance(stage_id, str) or not stage_id:
                raise ValueError("each stage descriptor requires a nonempty stage_id")
            if stage_id in recorded:
                raise ValueError(f"duplicate stage descriptor: {stage_id}")
            recorded[stage_id] = entry

    if supported_stages is not None:
        order = tuple(supported_stages)
    elif adapter_id in ("stage2", "stage2_gated", "stage2_integer"):
        order = STAGE2_GATED_STAGES
    elif adapter_id in ("stage3-integer", "stage3_integer") and bank_kind == "routed":
        order = STAGE3_INTEGER_EXPERT_STAGES
    else:
        order = STAGE3_SEQUENCE_EXPERT_STAGES
    if len(set(order)) != len(order):
        raise ValueError("supported_stages must contain unique stage IDs")
    expected = (
        _EXPECTED_STAGE3 if adapter_id == "stage3_sequence" and bank_kind == "routed"
        else _EXPECTED_STAGE3_INTEGER
        if adapter_id in ("stage3-integer", "stage3_integer") and bank_kind == "routed"
        else _EXPECTED_STAGE2_GATED
        if adapter_id in ("stage2", "stage2_gated", "stage2_integer")
        else frozenset()
    )
    stages: list[dict[str, Any]] = []
    for stage_id in order:
        if stage_id not in expected:
            stages.append({
                "stage_id": stage_id,
                "status": "unavailable",
                "reason": f"stage {stage_id!r} is unsupported for adapter {adapter_id!r} bank kind {bank_kind!r}",
            })
        elif stage_id not in recorded:
            stages.append({
                "stage_id": stage_id,
                "status": "unavailable",
                "reason": "stage was not recorded for this observation",
            })
        else:
            stages.append(_descriptor(stage_id, recorded[stage_id]))

    diagnostics: set[str] = set()
    raw_up = recorded.get("up_proj", {}).get("raw_value")
    if isinstance(raw_up, (int, float)) and not isinstance(raw_up, bool):
        if not _value_finite(raw_up, None):
            diagnostics.add("nonfinite")
        elif raw_up == 0:
            diagnostics.add("zero_before_mask")

    selected = recorded.get("top_k_selected", {}).get("selected")
    mask = recorded.get("masked", {})
    mask_decision = mask.get("mask_decision")
    if mask_decision is None and selected is not None:
        mask_decision = "kept" if bool(selected) else "removed"
    masked_value = mask.get("raw_value")
    pre_mask = recorded.get("relu_squared", {}).get("raw_value")
    if selected is False and isinstance(pre_mask, (int, float)) and pre_mask > 0 and masked_value == 0:
        diagnostics.add("removed_by_mask")

    rounded = recorded.get("rounded_pre_clamp", {}).get("raw_value")
    if isinstance(rounded, (int, float)) and rounded == 0:
        prior = mask.get("raw_value")
        if isinstance(prior, (int, float)) and prior != 0:
            diagnostics.add("rounded_to_zero")

    clamped = recorded.get("clamped", {}).get("raw_value")
    limits = recorded.get("clamped", {}).get("limits")
    if isinstance(rounded, (int, float)) and isinstance(clamped, (int, float)) and limits is not None:
        try:
            low, high = limits
            if rounded < low or rounded > high:
                diagnostics.add("clipped")
        except (TypeError, ValueError):
            pass
    if any("nonfinite" in stage.get("diagnostics", ()) for stage in stages):
        diagnostics.add("nonfinite")

    return {
        "schema_version": 1,
        "adapter_id": adapter_id,
        "bank_kind": bank_kind,
        "epsilon": epsilon,
        "stages": stages,
        "diagnostics": sorted(diagnostics),
    }


def inspect_observation(
    observations: Sequence[Mapping[str, Any]],
    *,
    bank_id: str,
    neuron_index: int,
    observation_id: str,
    adapter_id: str = "stage3_sequence",
    bank_kind: str = "routed",
    epsilon: float = 0.0,
    supported_stages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select a captured neuron observation and return its pipeline inspection."""
    matches = [
        item for item in observations
        if item.get("bank_id") == bank_id
        and item.get("neuron_index") == neuron_index
        and item.get("observation_id") == observation_id
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one captured observation, found {len(matches)}")
    result = inspect_pipeline(
        matches[0].get("stages", {}), adapter_id=adapter_id, bank_kind=bank_kind,
        epsilon=epsilon, supported_stages=supported_stages,
    )
    return {"observation_id": observation_id, "bank_id": bank_id, "neuron_index": neuron_index, **result}

