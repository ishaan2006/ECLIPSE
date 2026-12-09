"""INT8 endpoint occupancy, rounded-code saturation and update trends. [host]"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

SYMMETRIC_CLAMP_LIMIT = 127
REPRESENTATION_MINIMUM = -128


def _rounded_codes(values: np.ndarray, description: str) -> tuple[list[int], np.ndarray]:
    numeric = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{description} must contain only finite values")
    # The QAT quantizer uses round-to-nearest, ties-to-even; retain codes before clipping.
    rounded = np.rint(numeric)
    return [int(value) for value in rounded.flat], rounded


def track_int8_clamp_occupancy(
    weight_codes_int8: np.ndarray,
    pre_clamp_values: np.ndarray | None = None,
    *,
    endpoint_policy: str = "symmetric",
    layer_ids: np.ndarray | None = None,
    shifts: Mapping[int, int | None] | None = None,
    previous_pre_clamp_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize stored codes and optional pre-clamp QAT values.

    ``symmetric`` clips to [-127, 127]; ``asymmetric`` uses the int8 representation
    [-128, 127]. Endpoint occupancy is always distinct from overflow. Pre-clamp inputs
    are rounded with NumPy's ties-to-even rule before saturation is assessed.
    """
    codes = np.asarray(weight_codes_int8)
    if codes.dtype != np.int8:
        raise ValueError(f"weight codes must be int8, got dtype {codes.dtype}")
    if endpoint_policy not in {"symmetric", "asymmetric"}:
        raise ValueError("endpoint_policy must be 'symmetric' or 'asymmetric'")
    minimum = -127 if endpoint_policy == "symmetric" else REPRESENTATION_MINIMUM
    maximum = SYMMETRIC_CLAMP_LIMIT
    flat_codes = codes.reshape(-1)
    histogram = {str(code): int(np.count_nonzero(flat_codes == code)) for code in range(-128, 128)}
    report: dict[str, Any] = {
        "label": "[host]",
        "endpoint_policy": endpoint_policy,
        "code_minimum": minimum,
        "code_maximum": maximum,
        "total_codes": int(codes.size),
        "count_at_minus_128": int(np.count_nonzero(codes == -128)),
        "count_at_minus_127": int(np.count_nonzero(codes == -127)),
        "count_at_plus_127": int(np.count_nonzero(codes == 127)),
        "endpoint_occupancy": {
            "minimum": int(np.count_nonzero(codes == minimum)),
            "maximum": int(np.count_nonzero(codes == maximum)),
        },
        "code_histogram": histogram,
        "pre_clamp_available": pre_clamp_values is not None,
    }

    rounded: np.ndarray | None = None
    rounded_list: list[int] | None = None
    if pre_clamp_values is None:
        report["rounded_pre_clamp_codes"] = None
        report["proven_pre_clamp_overflow_count"] = None
        report["proven_pre_clamp_overflow_positive"] = None
        report["proven_pre_clamp_overflow_negative"] = None
        report["saturation_trend"] = None
        report["update_induced_saturation_count"] = None
    else:
        values = np.asarray(pre_clamp_values, dtype=np.float64)
        if values.shape != codes.shape:
            raise ValueError(f"pre_clamp_values shape {values.shape} does not match weight codes shape {codes.shape}")
        rounded_list, rounded = _rounded_codes(values, "pre_clamp_values")
        positive_mask = rounded > maximum
        negative_mask = rounded < minimum
        positive_overflow = int(np.count_nonzero(positive_mask))
        negative_overflow = int(np.count_nonzero(negative_mask))
        report["rounded_pre_clamp_codes"] = rounded_list
        report["proven_pre_clamp_overflow_positive"] = positive_overflow
        report["proven_pre_clamp_overflow_negative"] = negative_overflow
        report["proven_pre_clamp_overflow_count"] = positive_overflow + negative_overflow
        report["saturation_trend"] = None
        report["update_induced_saturation_count"] = None

        if previous_pre_clamp_values is not None:
            previous = np.asarray(previous_pre_clamp_values, dtype=np.float64)
            if previous.shape != codes.shape:
                raise ValueError(
                    f"previous_pre_clamp_values shape {previous.shape} does not match weight codes shape {codes.shape}"
                )
            _, previous_rounded = _rounded_codes(previous, "previous_pre_clamp_values")
            previous_saturated = (previous_rounded < minimum) | (previous_rounded > maximum)
            current_saturated = negative_mask | positive_mask
            previous_count = int(np.count_nonzero(previous_saturated))
            current_count = int(np.count_nonzero(current_saturated))
            report["saturation_trend"] = {
                "previous": previous_count,
                "current": current_count,
                "delta": current_count - previous_count,
            }
            report["update_induced_saturation_count"] = int(np.count_nonzero(current_saturated & ~previous_saturated))

    if layer_ids is not None:
        layers = np.asarray(layer_ids)
        if layers.shape != codes.shape:
            raise ValueError(f"layer_ids shape {layers.shape} does not match weight codes shape {codes.shape}")
        if not np.issubdtype(layers.dtype, np.integer):
            raise ValueError("layer_ids must contain integers")
        if shifts is not None and not isinstance(shifts, Mapping):
            raise TypeError("shifts must map layer IDs to integer shifts or null")
        if shifts is not None and any(
            value is not None and (not isinstance(value, (int, np.integer)) or isinstance(value, bool))
            for value in shifts.values()
        ):
            raise ValueError("shifts values must be integers or null")
        per_layer: dict[str, Any] = {}
        for layer in sorted(int(value) for value in np.unique(layers)):
            selected = layers == layer
            layer_codes = codes[selected]
            layer_item: dict[str, Any] = {
                "parameter_codes": int(layer_codes.size),
                "endpoint_occupancy": {
                    "minimum": int(np.count_nonzero(layer_codes == minimum)),
                    "maximum": int(np.count_nonzero(layer_codes == maximum)),
                },
                "code_histogram": {
                    str(code): int(np.count_nonzero(layer_codes == code)) for code in range(-128, 128)
                },
                "shift": shifts.get(layer) if shifts is not None else None,
            }
            if rounded is not None:
                layer_rounded = rounded[selected]
                layer_item["saturated_codes"] = int(
                    np.count_nonzero((layer_rounded < minimum) | (layer_rounded > maximum))
                )
            else:
                layer_item["saturated_codes"] = None
            per_layer[str(layer)] = layer_item
        report["per_layer"] = per_layer
    else:
        report["per_layer"] = None
    return report
