"""Adapter for the Stage 3 sequence model (train/stage3_model.py), host PyTorch, inference only.

Capability declaration:
- Routed banks: one per expert per layer, width ``expert_hidden - shared_anchor_units``.
- Anchor bank: one per layer when ``shared_anchor_units > 0``, width ``shared_anchor_units``, eligible on every
  valid observed row (anchors execute for all tokens).
- Stage semantics: the value counted is the final hidden value entering the down projection. With QAT enabled it
  is unsigned uint8 codes at scale 64 (zero point 0); quantization-specific counters are then available.
  Without QAT, quantization counters are unavailable (null), not zero.
- Top-k: ``top_k_mask`` applies a hard mask only when 0 < k < width; otherwise selection is not captured.
- Tied top-k membership is taken from the actual topk indices, never reconstructed.
"""

from __future__ import annotations

from tools.ffn_observatory.identity import (
    BANK_KIND_ANCHOR,
    BANK_KIND_ROUTED,
    BankTopology,
    ModelTopology,
    serialize_bank_identifier,
)
from train.stage3_model import ExpertMLP

ADAPTER_ID = "stage3-sequence"
ADAPTER_VERSION = "1"
REQUIRED_CONFIG_KEYS = (
    "num_layers",
    "expert_count",
    "expert_hidden",
    "shared_anchor_units",
    "top_k_mask",
    "qat",
    "width",
)


def build_topology(config: dict, *, model_fingerprint: str) -> ModelTopology:
    """Derive the bank topology from a validated Stage 3 config mapping."""
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"Stage 3 config is missing required keys: {missing}")
    layer_count = int(config["num_layers"])
    expert_count = int(config["expert_count"])
    expert_hidden = int(config["expert_hidden"])
    anchor_units = int(config["shared_anchor_units"])
    if layer_count <= 0 or expert_count <= 0:
        raise ValueError("num_layers and expert_count must be positive")
    if anchor_units < 0 or anchor_units >= expert_hidden:
        raise ValueError(f"shared_anchor_units {anchor_units} must be in [0, expert_hidden={expert_hidden})")
    routed_units = expert_hidden - anchor_units
    banks: list[BankTopology] = []
    for layer_index in range(layer_count):
        for expert_index in range(expert_count):
            banks.append(
                BankTopology(
                    bank_identifier=serialize_bank_identifier(layer_index, BANK_KIND_ROUTED, expert_index),
                    layer_index=layer_index,
                    bank_kind=BANK_KIND_ROUTED,
                    expert_index=expert_index,
                    neuron_count=routed_units,
                )
            )
        if anchor_units > 0:
            banks.append(
                BankTopology(
                    bank_identifier=serialize_bank_identifier(layer_index, BANK_KIND_ANCHOR, None),
                    layer_index=layer_index,
                    bank_kind=BANK_KIND_ANCHOR,
                    expert_index=None,
                    neuron_count=anchor_units,
                )
            )
    return ModelTopology(model_fingerprint=model_fingerprint, banks=tuple(banks))


def attach_session(model: object, session: object) -> None:
    """Attach the session to every Stage 3 FFN. Must be paired with detach_session in a finally block."""
    attached: list[int] = []
    try:
        mlps = getattr(model, "mlps", None)
        if mlps is None:
            mlps = [module for module in model.modules() if isinstance(module, ExpertMLP)]
        for layer_index, mlp in enumerate(mlps):
            mlp.attach_observer(session, layer_index)
            attached.append(layer_index)
    except BaseException:
        for layer_index in attached:
            mlps[layer_index].detach_observer()
        raise


def detach_session(model: object) -> None:
    mlps = getattr(model, "mlps", None)
    if mlps is None:
        mlps = [module for module in model.modules() if isinstance(module, ExpertMLP)]
    for mlp in mlps:
        mlp.detach_observer()


def capability_summary() -> dict:
    return {
        "adapter_id": ADAPTER_ID,
        "adapter_version": ADAPTER_VERSION,
        "observed_values": "final hidden values entering the down projection",
        "down_projection_input_capture": "the same final hidden tensor passed to each bank down projection",
        "routed_eligibility": "valid & observed & routed to this expert",
        "anchor_eligibility": "valid & observed",
        "stages": ["pre_mask", "masked", "selection", "pre_clamp_codes"],
        "quantization_dependent_counters": ["quantization_zero_count", "saturation_count", "boundary_count"],
        "not_supported": [
            "training mode",
            "cached generation",
            "attention heads",
            "integer inference",
            "per-position trace capture",
        ],
        "legacy_expert_mlp": {
            "supported": True,
            "stages": ["relu_squared_div_64", "stable_top32", "quantized_down_input"],
            "quantization": "signed int8 scale 1 when QAT is enabled",
        },
    }
