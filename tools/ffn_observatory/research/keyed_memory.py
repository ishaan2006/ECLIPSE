"""F72 / R72 keyed memory simulator: offline ceiling for E046 only [host].

Delta-rule associative memory, column-vector convention: memory M has shape (value_dimension, key_dimension), starts at
zero, and a write of key k and value v gives

    retrieved = M @ k                        (retrieve before update)
    M_next    = M + eta * (v - M @ k) @ k.T

With normalization "unit_norm_keys" the key is divided by its norm first. The update order is declared per spec: the
reported retrieval is either the value before the write or after it. Both are always returned.

Keys are ORACLE keys: the caller supplies the key of each write, so this is an upper bound on what a learned key
mechanism could do, not a deployable result. Quantization is not simulated; any policy other than "none" is rejected.
No kernel-performance or deployable-accuracy claim follows from this module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

NORMALIZATION_OPTIONS = ("none", "unit_norm_keys")
UPDATE_ORDER_OPTIONS = ("retrieve_before_update", "retrieve_after_update")
QUANTIZATION_POLICY_OPTIONS = ("none",)
ORACLE_DISCLOSURE = "keys are oracle keys supplied by the caller; this is a diagnostic ceiling, not a deployable mechanism"


@dataclass(frozen=True)
class KeyedMemorySpec:
    key_dimension: int
    value_dimension: int
    learning_rate_eta: float
    normalization: str
    update_order: str
    quantization_policy: str = "none"

    def __post_init__(self) -> None:
        if self.key_dimension < 1 or self.value_dimension < 1:
            raise ValueError(f"key and value dimensions must be at least 1, got {self.key_dimension}, "
                             f"{self.value_dimension}")
        if not math.isfinite(self.learning_rate_eta) or self.learning_rate_eta < 0:
            raise ValueError(f"learning_rate_eta must be finite and non-negative, got {self.learning_rate_eta}")
        if self.normalization not in NORMALIZATION_OPTIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATION_OPTIONS}, got {self.normalization!r}")
        if self.update_order not in UPDATE_ORDER_OPTIONS:
            raise ValueError(f"update_order must be one of {UPDATE_ORDER_OPTIONS}, got {self.update_order!r}")
        if self.quantization_policy not in QUANTIZATION_POLICY_OPTIONS:
            raise ValueError(f"quantization_policy {self.quantization_policy!r} is not simulated; "
                             f"allowed: {QUANTIZATION_POLICY_OPTIONS}")


def _prepared_key(key, spec: KeyedMemorySpec) -> np.ndarray:
    key = np.asarray(key, dtype=np.float64)
    if key.shape != (spec.key_dimension,):
        raise ValueError(f"key must have shape ({spec.key_dimension},), got {key.shape}")
    if spec.normalization == "unit_norm_keys":
        norm = float(np.linalg.norm(key))
        if norm == 0.0:
            raise ValueError("zero-norm key cannot be normalized")
        key = key / norm
    return key


def write_key_value(memory: np.ndarray, key, value, spec: KeyedMemorySpec) -> dict:
    key = _prepared_key(key, spec)
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (spec.value_dimension,):
        raise ValueError(f"value must have shape ({spec.value_dimension},), got {value.shape}")
    retrieved_before_update = memory @ key
    memory_after_update = memory + spec.learning_rate_eta * np.outer(value - retrieved_before_update, key)
    return {
        "memory_after_update": memory_after_update,
        "retrieved_before_update": retrieved_before_update,
        "retrieved_after_update": memory_after_update @ key,
    }


def run_keyed_memory_episode(spec: KeyedMemorySpec, writes: Sequence[tuple]) -> dict:
    memory = np.zeros((spec.value_dimension, spec.key_dimension))
    retrieved_before_all: list[np.ndarray] = []
    retrieved_after_all: list[np.ndarray] = []
    for key, value in writes:
        step = write_key_value(memory, key, value, spec)
        memory = step["memory_after_update"]
        retrieved_before_all.append(step["retrieved_before_update"])
        retrieved_after_all.append(step["retrieved_after_update"])
    reported_key = ("retrieved_before_update" if spec.update_order == "retrieve_before_update"
                    else "retrieved_after_update")
    reported_all = retrieved_before_all if reported_key == "retrieved_before_update" else retrieved_after_all
    return {
        "reported_retrievals": reported_all,
        "retrieved_before_update": retrieved_before_all,
        "retrieved_after_update": retrieved_after_all,
        "final_memory": memory,
        "update_order": spec.update_order,
        "oracle_keys_used": True,
        "disclosure": ORACLE_DISCLOSURE,
        "measurement_label": "[host]",
    }


def estimate_keyed_memory_cycles(*, key_dimension: int, value_dimension: int, writes: int,
                                 reads: int, include_write_update: bool = True) -> dict:
    """Offline [ESTIMATE] only: operation-count ceiling for dense INT8 plain-C work.

    The existing estimator has no vector/matrix primitives. This deliberately transparent proxy
    counts MACs and requantized outputs and applies its dense-layer constants; it is not a kernel
    model and must not be treated as measured or deployable performance.
    """
    if any(not isinstance(x, int) or x < 0 for x in (key_dimension, value_dimension, writes, reads)):
        raise ValueError("dimensions and operation counts must be non-negative integers")
    if key_dimension == 0 or value_dimension == 0:
        raise ValueError("key_dimension and value_dimension must be positive")
    from compiler.estimate_kernel_cycles import predict_dense_int8_layer_cycles_plain_c

    write_count = writes if include_write_update else 0
    # Delta write: M@k (V*K), outer residual*k (V*K); read M@k (V*K).
    macs = (2 * write_count + reads) * key_dimension * value_dimension
    outputs = (write_count + reads) * value_dimension
    # One dense call per conceptual vector operation, dimensions chosen to reproduce aggregate MACs.
    # The estimator charges requantization per output; this is an intentionally conservative proxy.
    estimate = predict_dense_int8_layer_cycles_plain_c(key_dimension, value_dimension, False)
    mac_cycles = estimate - value_dimension * 3041.966
    cycles = ((2 * write_count + reads) * mac_cycles + outputs * 3041.966)
    return {"macs": macs, "requantized_outputs": outputs, "cycles": cycles,
            "label": "[ESTIMATE]", "basis": "plain-C dense INT8 proxy constants from compiler/estimate_kernel_cycles.py",
            "limitation": "not a keyed-memory kernel model; no M matrix read/write traffic, normalization, or dispatch overhead modeled"}
