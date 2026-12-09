"""Observation contract for the Stage 3 integer student reference.

The adapter observes caller-supplied recorded stages; it never guesses integer
support from the primitive operators and does not instrument inference itself.
"""

from __future__ import annotations

from collections.abc import Mapping

from tools.ffn_observatory.identity import (
    BANK_KIND_ROUTED,
    BankTopology,
    ModelTopology,
    serialize_bank_identifier,
)
from tools.ffn_observatory.pipeline import STAGE3_INTEGER_EXPERT_STAGES

ADAPTER_ID = "stage3-integer"
ADAPTER_VERSION = "1"


def build_topology(
    *, layers: int, experts: int, hidden_units: int, model_fingerprint: str,
) -> ModelTopology:
    """Build the routed-bank topology declared by an integer reference configuration."""
    for name, value in (("layers", layers), ("experts", experts), ("hidden_units", hidden_units)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not model_fingerprint:
        raise ValueError("model_fingerprint must be nonempty")
    banks = tuple(
        BankTopology(
            bank_identifier=serialize_bank_identifier(layer, BANK_KIND_ROUTED, expert),
            layer_index=layer,
            bank_kind=BANK_KIND_ROUTED,
            expert_index=expert,
            neuron_count=hidden_units,
        )
        for layer in range(layers)
        for expert in range(experts)
    )
    return ModelTopology(model_fingerprint, banks)


def stage_descriptors() -> tuple[dict, ...]:
    """Return actual Stage 3 integer expert stages with explicit units and operation ordering."""
    # The reference evaluates positive-square, clamps to uint8, then applies
    # top-k. In particular it differs from the float model's quantization order.
    representations = (
        ("int32", None, None, None, "signed projection accumulator before activation"),
        ("int64", None, None, None, "max(0, accumulator)^2 before /64 rounding"),
        ("uint8", 1 / 64, 0, [0, 255], "rounded positive square, clamped before top-k"),
        ("bool", None, None, [0, 1], "actual stable top-k membership; ties favor lower index"),
        ("uint8", 1 / 64, 0, [0, 255], "quantized code after actual top-k mask"),
        ("uint8", 1 / 64, 0, [0, 255], "exact input passed to integer down projection"),
    )
    descriptors = []
    for order, (stage, representation) in enumerate(zip(STAGE3_INTEGER_EXPERT_STAGES, representations, strict=True)):
        dtype, scale, zero_point, limits, formula = representation
        descriptors.append(
        {
            "adapter_id": ADAPTER_ID,
            "adapter_version": ADAPTER_VERSION,
            "stage_id": stage,
            "order": order,
            "dtype": dtype,
            "scale": scale,
            "zero_point": zero_point,
            "signed": dtype in ("int32", "int64"),
            "limits": limits,
            "formula": formula,
            "label": "[host-int]",
        }
        )
    return tuple(descriptors)


def capability_summary() -> dict:
    return {
        "adapter_id": ADAPTER_ID,
        "adapter_version": ADAPTER_VERSION,
        "result_label": "[host-int]",
        "integer_representation": {
            "dtype": "uint8", "scale": 1 / 64, "zero_point": 0, "signed": False,
            "limits": [0, 255], "saturation": "clamp to [0, 255]",
        },
        "stages": list(stage_descriptors()),
        "supported_banks": [BANK_KIND_ROUTED],
        "unsupported_stages": ["shared_anchor", "recurrent_state", "attention", "logits", "runtime_output"],
        "unsupported_capabilities": [
            "model execution instrumentation", "per-position integer capture", "float/integer parity declaration",
        ],
        "semantic_mismatches": [
            "integer positive-ReLU-square then uint8 quantization occurs before top-k; float sequence path applies its own order",
            "stage3_integer_ops.relu_squared_expert squares signed accumulators before the integer student's ReLU path; standalone primitive semantics are not inferred here",
        ],
    }


def validate_stage_trace(stages: Mapping[str, object]) -> dict[str, object]:
    """Validate captured integer stage names; absent stages stay unavailable."""
    unknown = sorted(set(stages) - set(STAGE3_INTEGER_EXPERT_STAGES))
    if unknown:
        raise ValueError(f"unsupported Stage 3 integer stages: {unknown}")
    return {stage: stages[stage] for stage in STAGE3_INTEGER_EXPERT_STAGES if stage in stages}
