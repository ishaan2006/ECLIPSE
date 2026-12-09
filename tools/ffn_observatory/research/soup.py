"""Checkpoint interpolation and soup evaluator (O39 / R39) [host].

Float interpolation over aligned parameter structures, applied before requantization. Rules:
- Both checkpoints must have the same keys, shapes and dtypes, or the call is refused.
- Buffers (named by the caller) are validated: they must be exactly equal, then copied. They are never averaged.
- Quantization shifts (frozen-shift policy) must be identical across sources, then carried to the result.
- Shared training lineage is validated across source checkpoints; mismatched lineages are refused.
- Requantization effects (distortion, SNR, MSE) can be measured between continuous float and quantized forms.
- Source checkpoints are never modified: every output tensor is a new tensor.
Endpoints reproduce the sources exactly: coefficient 0 returns the first source, coefficient 1 the second.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch


class StructureMismatchError(ValueError):
    """Two checkpoints do not have the same parameter keys, shapes or dtypes."""


class BufferMismatchError(ValueError):
    """A buffer differs between checkpoints. Buffers are validated, never averaged."""


class FrozenShiftMismatchError(ValueError):
    """Quantization shifts differ between checkpoints."""


class LineageMismatchError(ValueError):
    """Checkpoints do not share a documented training lineage."""


class EndpointParityError(ValueError):
    """Quantized representation endpoint check failed: source checkpoint not reproduced bit-exactly."""


@dataclass(frozen=True)
class SoupResult:
    state: dict
    frozen_shifts: dict = field(default_factory=dict)
    weights: tuple = ()
    lineage: str | None = None


def normalize_soup_weights(raw_weights: Sequence[float]) -> list[float]:
    """Scale non-negative weights to sum to one. Refuses negative or zero-total weights."""
    if not raw_weights:
        raise ValueError("at least one checkpoint weight is required")
    if any(weight < 0 for weight in raw_weights):
        raise ValueError(f"soup weights must be non-negative, got {list(raw_weights)}")
    total = float(sum(raw_weights))
    if total <= 0.0:
        raise ValueError("soup weights must have a positive total")
    return [float(weight) / total for weight in raw_weights]


def validate_shared_lineage(
    states: Sequence[Mapping[str, torch.Tensor]],
    lineages: Sequence[object] | None = None,
) -> str | None:
    """Validate that checkpoints originate from a shared training lineage."""
    if lineages is not None:
        if len(lineages) != len(states):
            raise LineageMismatchError(f"expected {len(states)} lineage identifiers, got {len(lineages)}")
        first_lineage = lineages[0]
        for idx, lineage in enumerate(lineages[1:], start=1):
            if lineage != first_lineage:
                raise LineageMismatchError(
                    f"checkpoint {idx} lineage {lineage!r} differs from checkpoint 0 lineage {first_lineage!r}"
                )
        return str(first_lineage)

    # Inspect embedded metadata in states if present
    embedded: list[object] = []
    lineage_keys = ("__lineage__", "lineage", "lineage_id", "parent_hash")
    for state in states:
        for k in lineage_keys:
            if k in state:
                val = state[k]
                embedded.append(val.item() if isinstance(val, torch.Tensor) and val.numel() == 1 else val)
                break
    if embedded:
        if len(embedded) != len(states):
            raise LineageMismatchError(
                f"only {len(embedded)} of {len(states)} checkpoints contain lineage metadata"
            )
        first_lin = embedded[0]
        for idx, lin in enumerate(embedded[1:], start=1):
            if lin != first_lin:
                raise LineageMismatchError(
                    f"checkpoint {idx} embedded lineage {lin!r} differs from checkpoint 0 lineage {first_lin!r}"
                )
        return str(first_lin)
    return None


METADATA_KEYS = frozenset({"__lineage__", "lineage", "lineage_id", "parent_hash", "__metadata__"})


def _check_same_structure(states: Sequence[Mapping[str, torch.Tensor]]) -> None:
    reference = states[0]
    for index, state in enumerate(states[1:], start=1):
        if set(state) != set(reference):
            missing = sorted(set(reference) ^ set(state))
            raise StructureMismatchError(f"checkpoint {index} has different keys: {missing[:5]}")
        for name in reference:
            ref_val = reference[name]
            cur_val = state[name]
            if name in METADATA_KEYS or not isinstance(ref_val, torch.Tensor):
                continue
            if not isinstance(cur_val, torch.Tensor):
                raise StructureMismatchError(f"checkpoint {index} tensor {name}: expected Tensor, got {type(cur_val)}")
            if cur_val.shape != ref_val.shape or cur_val.dtype != ref_val.dtype:
                raise StructureMismatchError(
                    f"checkpoint {index} tensor {name}: shape/dtype {tuple(cur_val.shape)} {cur_val.dtype} "
                    f"differs from {tuple(ref_val.shape)} {ref_val.dtype}"
                )


def _check_buffers_and_shifts(states, buffer_keys, frozen_shifts) -> dict:
    reference = states[0]
    for index, state in enumerate(states[1:], start=1):
        for name in sorted(buffer_keys):
            if not torch.equal(state[name], reference[name]):
                raise BufferMismatchError(f"buffer {name} differs in checkpoint {index}; buffers are not averaged")
    if frozen_shifts is None:
        return {}
    if len(frozen_shifts) != len(states):
        raise FrozenShiftMismatchError("one frozen-shift mapping is required per checkpoint")
    for index, shifts in enumerate(frozen_shifts[1:], start=1):
        if dict(shifts) != dict(frozen_shifts[0]):
            raise FrozenShiftMismatchError(f"checkpoint {index} frozen shifts differ from checkpoint 0")
    return dict(frozen_shifts[0])


def soup_checkpoints(
    states: Sequence[Mapping[str, torch.Tensor]],
    raw_weights: Sequence[float],
    *,
    buffer_keys: set[str],
    frozen_shifts: Sequence[Mapping[str, int]] | None = None,
    lineages: Sequence[object] | None = None,
) -> SoupResult:
    """Weighted float average of parameters. Buffers and frozen shifts are validated and carried, not averaged."""
    if len(states) != len(raw_weights):
        raise ValueError(f"{len(states)} checkpoints but {len(raw_weights)} weights")
    lineage = validate_shared_lineage(states, lineages)
    _check_same_structure(states)
    shifts = _check_buffers_and_shifts(states, buffer_keys, frozen_shifts)
    weights = normalize_soup_weights(raw_weights)
    result: dict[str, torch.Tensor] = {}
    for name in states[0]:
        if name in METADATA_KEYS or not isinstance(states[0][name], torch.Tensor):
            result[name] = states[0][name]
            continue
        if name in buffer_keys:
            result[name] = states[0][name].clone()
            continue
        accumulated = torch.zeros_like(states[0][name], dtype=torch.float64)
        for state, weight in zip(states, weights):
            accumulated += weight * state[name].to(torch.float64)
        result[name] = accumulated.to(states[0][name].dtype)
    return SoupResult(state=result, frozen_shifts=shifts, weights=tuple(weights), lineage=lineage)


def interpolate_checkpoints(
    first: Mapping[str, torch.Tensor],
    second: Mapping[str, torch.Tensor],
    coefficient_for_second: float,
    *,
    buffer_keys: set[str],
    frozen_shifts: Sequence[Mapping[str, int]] | None = None,
    lineages: Sequence[object] | None = None,
) -> SoupResult:
    """(1 - t) * first + t * second for t in [0, 1]. t = 0 gives first exactly, t = 1 gives second exactly."""
    if not 0.0 <= coefficient_for_second <= 1.0:
        raise ValueError(f"interpolation coefficient must be in [0, 1], got {coefficient_for_second}")
    return soup_checkpoints(
        [first, second],
        [1.0 - coefficient_for_second, coefficient_for_second],
        buffer_keys=buffer_keys,
        frozen_shifts=frozen_shifts,
        lineages=lineages,
    )


def requantize_tensor(
    tensor: torch.Tensor,
    *,
    scale: float = 1.0,
    code_minimum: int = -128,
    code_maximum: int = 127,
    zero_point: int = 0,
    representation: str = "int8",
    shift_bits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Requantize continuous float tensor to a declared quantized representation.

    Returns (quantized_integer_tensor, dequantized_float_tensor).
    """
    if shift_bits is not None and shift_bits > 0:
        multiplier = 1 << shift_bits
        scaled = tensor * multiplier
        rounded = torch.round(scaled)
        clamped = torch.clamp(rounded, code_minimum, code_maximum)
        dequantized = clamped / multiplier
        return clamped.to(torch.int32), dequantized.to(tensor.dtype)

    if scale <= 0:
        raise ValueError(f"quantization scale must be positive, got {scale}")

    scaled = (tensor / scale) + zero_point
    rounded = torch.round(scaled)
    clamped = torch.clamp(rounded, code_minimum, code_maximum)
    dequantized = (clamped - zero_point) * scale

    if representation in ("int8", "signed_codes"):
        quantized = clamped.to(torch.int8)
    elif representation in ("uint8", "unsigned_codes"):
        quantized = clamped.to(torch.uint8)
    else:
        quantized = clamped.to(torch.int32)

    return quantized, dequantized.to(tensor.dtype)


def requantize_state_dict(
    state: Mapping[str, torch.Tensor],
    *,
    buffer_keys: set[str],
    quantization_spec: Mapping[str, object] | None = None,
    frozen_shifts: Mapping[str, int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Requantize all non-buffer parameters in state according to declared representation.

    Returns (quantized_state, dequantized_state). Buffers are copied without quantization.
    """
    spec = dict(quantization_spec or {})
    scale = float(spec.get("scale", 1.0))
    code_min = int(spec.get("code_minimum", -128))
    code_max = int(spec.get("code_maximum", 127))
    zero_point = int(spec.get("zero_point", 0))
    representation = str(spec.get("representation", "int8"))

    quantized_state: dict[str, torch.Tensor] = {}
    dequantized_state: dict[str, torch.Tensor] = {}

    for name, tensor in state.items():
        if name in buffer_keys:
            quantized_state[name] = tensor.clone()
            dequantized_state[name] = tensor.clone()
            continue
        shift = frozen_shifts.get(name) if frozen_shifts else None
        q, dq = requantize_tensor(
            tensor,
            scale=scale,
            code_minimum=code_min,
            code_maximum=code_max,
            zero_point=zero_point,
            representation=representation,
            shift_bits=shift,
        )
        quantized_state[name] = q
        dequantized_state[name] = dq

    return quantized_state, dequantized_state


def measure_requantization_effects(
    continuous_state: Mapping[str, torch.Tensor],
    requantized_dequantized_state: Mapping[str, torch.Tensor] | None = None,
    *,
    buffer_keys: set[str] | None = None,
    quantization_spec: Mapping[str, object] | None = None,
    frozen_shifts: Mapping[str, int] | None = None,
) -> dict:
    """Measure quantization distortion between continuous float parameters and their requantized representations.

    Measures MSE, max error, MAE, SNR (dB), and element counts per tensor and overall.
    """
    buffers = buffer_keys or set()
    if requantized_dequantized_state is None:
        _, dq_state = requantize_state_dict(
            continuous_state,
            buffer_keys=buffers,
            quantization_spec=quantization_spec,
            frozen_shifts=frozen_shifts,
        )
    else:
        dq_state = requantized_dequantized_state

    per_tensor: dict[str, dict[str, float]] = {}
    total_sq_err = 0.0
    total_abs_err = 0.0
    total_elements = 0
    total_signal_pow = 0.0
    max_err = 0.0

    for name, tensor in continuous_state.items():
        if name in buffers:
            continue
        c = tensor.to(torch.float64)
        dq = dq_state[name].to(torch.float64)
        diff = c - dq
        numel = diff.numel()
        if numel == 0:
            continue
        sq_err = torch.sum(diff ** 2).item()
        abs_err = torch.sum(torch.abs(diff)).item()
        sig_pow = torch.sum(c ** 2).item()
        t_max = torch.max(torch.abs(diff)).item()

        t_mse = sq_err / numel
        t_mae = abs_err / numel
        t_snr = 10.0 * math.log10(sig_pow / sq_err) if sq_err > 0 and sig_pow > 0 else (float("inf") if sq_err == 0 else 0.0)

        per_tensor[name] = {
            "mse": float(t_mse),
            "max_error": float(t_max),
            "mae": float(t_mae),
            "snr_db": float(t_snr),
            "element_count": numel,
        }

        total_sq_err += sq_err
        total_abs_err += abs_err
        total_signal_pow += sig_pow
        total_elements += numel
        max_err = max(max_err, t_max)

    overall_mse = (total_sq_err / total_elements) if total_elements > 0 else 0.0
    overall_mae = (total_abs_err / total_elements) if total_elements > 0 else 0.0
    overall_snr = (
        10.0 * math.log10(total_signal_pow / total_sq_err)
        if total_sq_err > 0 and total_signal_pow > 0
        else (float("inf") if total_sq_err == 0 else 0.0)
    )

    return {
        "overall_mse": float(overall_mse),
        "overall_max_error": float(max_err),
        "overall_mae": float(overall_mae),
        "overall_snr_db": float(overall_snr),
        "total_elements": total_elements,
        "per_tensor": per_tensor,
    }


def verify_quantized_endpoints(
    first: Mapping[str, torch.Tensor],
    second: Mapping[str, torch.Tensor],
    *,
    buffer_keys: set[str],
    quantization_spec: Mapping[str, object] | None = None,
    frozen_shifts: Sequence[Mapping[str, int]] | None = None,
    lineages: Sequence[object] | None = None,
) -> dict:
    """Verify that interpolation endpoints (t=0 and t=1) bit-exactly reproduce source checkpoints
    under the declared representation.

    Refuses mismatched parameter structures, incompatible buffers, differing shifts or mismatched lineages.
    Raises EndpointParityError if an endpoint does not match the source checkpoint.
    """
    _check_same_structure([first, second])
    shifts = _check_buffers_and_shifts([first, second], buffer_keys, frozen_shifts)
    validate_shared_lineage([first, second], lineages)

    # Check endpoint 0 (t = 0.0)
    res_0 = interpolate_checkpoints(
        first, second, 0.0, buffer_keys=buffer_keys, frozen_shifts=frozen_shifts, lineages=lineages
    )
    # Check endpoint 1 (t = 1.0)
    res_1 = interpolate_checkpoints(
        first, second, 1.0, buffer_keys=buffer_keys, frozen_shifts=frozen_shifts, lineages=lineages
    )

    if quantization_spec is not None:
        q0, _ = requantize_state_dict(
            res_0.state, buffer_keys=buffer_keys, quantization_spec=quantization_spec, frozen_shifts=shifts
        )
        q1, _ = requantize_state_dict(
            res_1.state, buffer_keys=buffer_keys, quantization_spec=quantization_spec, frozen_shifts=shifts
        )
        q_src0, _ = requantize_state_dict(
            first, buffer_keys=buffer_keys, quantization_spec=quantization_spec, frozen_shifts=shifts
        )
        q_src1, _ = requantize_state_dict(
            second, buffer_keys=buffer_keys, quantization_spec=quantization_spec, frozen_shifts=shifts
        )

        for name in first:
            if not torch.equal(q0[name], q_src0[name]):
                raise EndpointParityError(f"Endpoint t=0.0 does not match first checkpoint on {name!r}")
            if not torch.equal(q1[name], q_src1[name]):
                raise EndpointParityError(f"Endpoint t=1.0 does not match second checkpoint on {name!r}")
    else:
        for name in first:
            if not torch.equal(res_0.state[name], first[name]):
                raise EndpointParityError(f"Endpoint t=0.0 does not match first checkpoint on {name!r}")
            if not torch.equal(res_1.state[name], second[name]):
                raise EndpointParityError(f"Endpoint t=1.0 does not match second checkpoint on {name!r}")

    return {
        "endpoint_0_reproduced": True,
        "endpoint_1_reproduced": True,
        "keys_verified": sorted(first.keys()),
    }


def evaluate_interpolation_grid(
    first: Mapping[str, torch.Tensor],
    second: Mapping[str, torch.Tensor],
    *,
    coefficients: Sequence[float],
    buffer_keys: set[str],
    selection_accuracy_function: Callable[[Mapping[str, torch.Tensor]], float],
    quantization_spec: Mapping[str, object] | None = None,
    frozen_shifts: Sequence[Mapping[str, int]] | None = None,
    lineages: Sequence[object] | None = None,
) -> list[dict]:
    """Measure selection accuracy and quantization effects at each predeclared coefficient.

    The accuracy function is injected. When a quantization spec or frozen shifts are provided,
    quantization effects are measured and included in each record.
    """
    records = []
    for coefficient in coefficients:
        result = interpolate_checkpoints(
            first, second, coefficient, buffer_keys=buffer_keys, frozen_shifts=frozen_shifts, lineages=lineages
        )
        acc = selection_accuracy_function(result.state)
        rec = {
            "coefficient": coefficient,
            "selection_accuracy": float(acc),
        }
        if quantization_spec is not None or frozen_shifts is not None:
            shifts = result.frozen_shifts if result.frozen_shifts else None
            effects = measure_requantization_effects(
                result.state, buffer_keys=buffer_keys, quantization_spec=quantization_spec, frozen_shifts=shifts
            )
            rec["quantization_effects"] = effects
            rec["mse"] = effects["overall_mse"]
            rec["snr_db"] = effects["overall_snr_db"]
        records.append(rec)
    return records
