"""P4-T06.2: ternary group quantizer shared by the Stage 2 arms (E016, E017, E018). Host only.

Along the input dimension of a weight matrix [out_features, in_features], each group of `group_size` inputs has one scale:
    scale = mean(|w|) over the group
    code  = clamp(round(w / scale), -1, +1)          (integers -1, 0, +1)
    dequantized = code * scale
Groups with scale 0 (all weights zero) get code 0.

Training uses a straight-through estimator (STE): forward returns the dequantized weights, backward passes the gradient
unchanged where |w / scale| <= 1 (inside the clamp range) and zeroes it elsewhere. The scale is treated as a constant.
"""

import numpy as np
import torch


def validate_weight_shape_and_group_size(weight_shape, group_size):
    if len(weight_shape) != 2:
        raise ValueError(f"weights must be 2-D [out, in], got shape {tuple(weight_shape)}")
    if group_size < 1:
        raise ValueError(f"group_size must be at least 1, got {group_size}")
    if weight_shape[1] % group_size:
        raise ValueError(f"input size {weight_shape[1]} is not a multiple of group_size {group_size}")


def quantize_weight_matrix_to_ternary_groups_numpy(weights, group_size=128):
    """Return (codes int8 [out, in] in {-1, 0, +1}, scales float64 [out, in // group_size])."""
    weights = np.asarray(weights, dtype=np.float64)
    validate_weight_shape_and_group_size(weights.shape, group_size)
    output_size, input_size = weights.shape
    grouped = weights.reshape(output_size, input_size // group_size, group_size)
    scales = np.abs(grouped).mean(axis=2)
    safe_scales = np.where(scales == 0.0, 1.0, scales)
    codes = np.clip(np.round(grouped / safe_scales[:, :, None]), -1, 1)
    codes = np.where(scales[:, :, None] == 0.0, 0.0, codes)
    return codes.reshape(output_size, input_size).astype(np.int8), scales


def dequantize_ternary_groups_numpy(codes, scales, group_size=128):
    output_size, input_size = codes.shape
    grouped_codes = codes.reshape(output_size, input_size // group_size, group_size).astype(np.float64)
    return (grouped_codes * scales[:, :, None]).reshape(output_size, input_size)


class TernaryGroupStraightThroughQuantize(torch.autograd.Function):
    """Forward: dequantized ternary weights. Backward: straight-through inside the clamp range, zero outside."""

    @staticmethod
    def forward(context, weights, group_size):
        validate_weight_shape_and_group_size(tuple(weights.shape), group_size)
        output_size, input_size = weights.shape
        grouped = weights.reshape(output_size, input_size // group_size, group_size)
        scales = grouped.abs().mean(dim=2, keepdim=True).detach()
        safe_scales = torch.where(scales == 0, torch.ones_like(scales), scales)
        normalized = grouped / safe_scales
        codes = torch.where(scales == 0, torch.zeros_like(normalized), torch.clamp(torch.round(normalized), -1.0, 1.0))
        context.save_for_backward(normalized)
        context.input_shape = weights.shape
        context.group_size = group_size
        return (codes * scales).reshape(output_size, input_size)

    @staticmethod
    def backward(context, gradient_output):
        (normalized,) = context.saved_tensors
        output_size, input_size = context.input_shape
        gradient_grouped = gradient_output.reshape(output_size, input_size // context.group_size, context.group_size)
        inside_clamp_range = (normalized.abs() <= 1.0).to(gradient_grouped.dtype)
        return (gradient_grouped * inside_clamp_range).reshape(output_size, input_size), None


def ternary_group_straight_through_quantize(weights, group_size=128):
    return TernaryGroupStraightThroughQuantize.apply(weights, group_size)
