"""Wide-integer operation bounds for Stage 3 accumulator and intermediate checks."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class OperationBound:
    layer: int
    op_name: str
    source_location: str
    accumulator_bits: int
    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        if self.layer < 0 or not self.op_name or not self.source_location:
            raise ValueError("layer, op_name, and source_location are required")
        if self.accumulator_bits < 2 or self.minimum > self.maximum:
            raise ValueError("invalid accumulator width or bounds")

    @property
    def safe(self) -> bool:
        low = -(1 << (self.accumulator_bits - 1))
        high = (1 << (self.accumulator_bits - 1)) - 1
        return self.minimum >= low and self.maximum <= high

    def record(self) -> dict:
        return {**asdict(self), "safe": self.safe, "target_minimum": -(1 << (self.accumulator_bits - 1)),
                "target_maximum": (1 << (self.accumulator_bits - 1)) - 1}


def dot_product_bound(layer: int, op_name: str, source_location: str, input_count: int,
                      weight_min: int, weight_max: int, activation_min: int, activation_max: int,
                      accumulator_bits: int = 24) -> OperationBound:
    """Bound a dot-product accumulator by summing per-product extrema using Python ints."""
    if input_count <= 0 or weight_min > weight_max or activation_min > activation_max:
        raise ValueError("dot-product dimensions and operand ranges must be valid")
    products = (weight_min * activation_min, weight_min * activation_max,
                weight_max * activation_min, weight_max * activation_max)
    lo, hi = min(products), max(products)
    return OperationBound(layer, op_name, source_location, accumulator_bits, input_count * lo, input_count * hi)


def analyze_operations(operations: Iterable[OperationBound]) -> dict:
    """Report all operation bounds and the first unsafe stage in execution order."""
    records = [operation.record() for operation in operations]
    first_unsafe = next((row for row in records if not row["safe"]), None)
    return {"label": "[host-int]", "status": "unsafe" if first_unsafe else "safe", "operations": records,
            "first_unsafe": first_unsafe}


def analyze_stage3_reference_bounds() -> dict:
    """Static bounds from the reference's declared operand domains and execution order."""
    from reference.stage3_integer_student_reference import (
        ATTENTION_DIMENSION,
        MODEL_WIDTH,
        RESIDUAL_ABSOLUTE_LIMIT,
        SIGNED_24_BIT_LIMIT,
    )

    i8_dot = dot_product_bound(0, "int8_projection_dot", "reference/stage3_integer_student_reference.py:int8_matrix_vector_product",
                               520, -127, 127, -128, 255, 24)
    attn_dot = dot_product_bound(0, "attention_qk_dot", "reference/stage3_integer_student_reference.py:_attention_layer",
                                 ATTENTION_DIMENSION, -128, 127, -128, 127, 32)
    softmax_weighted_values = OperationBound(0, "attention_weighted_value_sum",
        "reference/stage3_integer_student_reference.py:_attention_layer", 32,
        -128 * 255 * 127, 128 * 255 * 127)
    rms_squares = OperationBound(0, "rms_sum_of_squares", "reference/stage3_integer_student_reference.py:rms_normalize_to_residual_format",
        64, 0, MODEL_WIDTH * RESIDUAL_ABSOLUTE_LIMIT ** 2)
    hidden_square = OperationBound(0, "expert_positive_accumulator_square",
        "reference/stage3_integer_student_reference.py:_expert_layer", 64, 0, SIGNED_24_BIT_LIMIT ** 2)
    return analyze_operations([i8_dot, attn_dot, softmax_weighted_values, rms_squares, hidden_square])


def analyze_observed_intermediates(records: Iterable[dict]) -> dict:
    """Check explicit wide-arithmetic intermediate values and retain their first unsafe stage."""
    operations = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"intermediate {index} must be an object")
        value = record.get("value")
        bits = record.get("accumulator_bits")
        layer = record.get("layer")
        op_name = record.get("op_name")
        source_location = record.get("source_location")
        if any(type(v) is not int for v in (value, bits, layer)) or not isinstance(op_name, str) or not isinstance(source_location, str):
            raise ValueError(f"intermediate {index} needs integer value/bits/layer and op/source strings")
        operations.append(OperationBound(layer, op_name, source_location, bits, value, value))
    return analyze_operations(operations)
