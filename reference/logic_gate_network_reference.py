"""Bit-exact byte-level reference for the MNIST logic gate network (manual P2-T05 / P2-T06).

Signals are uint8 bytes that are either 0x00 (false) or 0xFF (true). Each gate reads two earlier signals and
applies one of 16 boolean functions with bitwise operators, exactly as the calculator will.

Signal numbering: indices 0..767 are the input bits (pixel * 3 + threshold_index), then gate outputs in
gate order. Each gate record is 5 bytes: [function_index uint8, input_a uint16 LE, input_b uint16 LE].
Gates in layer L read only from the signals of layer L-1 (or from the inputs for the first layer).
"""

import numpy as np

INPUT_PIXELS_PER_IMAGE = 256
THERMOMETER_THRESHOLDS = (64, 128, 192)
INPUT_SIGNAL_COUNT = INPUT_PIXELS_PER_IMAGE * len(THERMOMETER_THRESHOLDS)
TRUE_BYTE = 0xFF
FALSE_BYTE = 0x00
NUMBER_OF_GATE_FUNCTIONS = 16
GATE_RECORD_BYTES = 5
GATE_FUNCTION_NAMES = (
    "FALSE", "AND", "A_AND_NOT_B", "A", "NOT_A_AND_B", "B", "XOR", "OR",
    "NOR", "XNOR", "NOT_B", "A_OR_NOT_B", "NOT_A", "NOT_A_OR_B", "NAND", "TRUE",
)


def binarize_pixels_to_thermometer_bytes(pixels_uint8: np.ndarray) -> np.ndarray:
    """[N, 256] uint8 pixels -> [N, 768] signal bytes. Pixel p gives bits (p >= 64, p >= 128, p >= 192)."""
    if pixels_uint8.dtype != np.uint8 or pixels_uint8.ndim != 2 or pixels_uint8.shape[1] != INPUT_PIXELS_PER_IMAGE:
        raise ValueError(f"pixels must be uint8 [N, 256], got {pixels_uint8.dtype} {pixels_uint8.shape}")
    thresholds = np.array(THERMOMETER_THRESHOLDS, dtype=np.uint8)
    bits_true = pixels_uint8[:, :, None] >= thresholds[None, None, :]
    number_of_images = pixels_uint8.shape[0]
    return np.where(bits_true.reshape(number_of_images, INPUT_SIGNAL_COUNT), TRUE_BYTE, FALSE_BYTE).astype(np.uint8)


def apply_gate_function_bytes(function_index: int, input_a_bytes: np.ndarray, input_b_bytes: np.ndarray) -> np.ndarray:
    """Byte form of the 16 gate functions (manual table). Inputs must be 0x00 or 0xFF."""
    a, b = input_a_bytes, input_b_bytes
    if function_index == 0:
        return np.zeros_like(a)
    if function_index == 1:
        return a & b
    if function_index == 2:
        return a & ~b
    if function_index == 3:
        return a.copy()
    if function_index == 4:
        return ~a & b
    if function_index == 5:
        return b.copy()
    if function_index == 6:
        return a ^ b
    if function_index == 7:
        return a | b
    if function_index == 8:
        return ~(a | b)
    if function_index == 9:
        return ~(a ^ b)
    if function_index == 10:
        return ~b
    if function_index == 11:
        return a | ~b
    if function_index == 12:
        return ~a
    if function_index == 13:
        return ~a | b
    if function_index == 14:
        return ~(a & b)
    if function_index == 15:
        return np.full_like(a, TRUE_BYTE)
    raise ValueError(f"gate function index {function_index} is outside 0..15")


def evaluate_gate_network_on_signal_bytes(
    gate_function_indices: np.ndarray,
    input_a_signal_indices: np.ndarray,
    input_b_signal_indices: np.ndarray,
    gates_per_layer: tuple[int, ...],
    input_signal_bytes: np.ndarray,
) -> np.ndarray:
    """Evaluates all layers. Returns the last layer's output bytes, shape [N, gates_per_layer[-1]]."""
    if input_signal_bytes.dtype != np.uint8 or input_signal_bytes.shape[1] != INPUT_SIGNAL_COUNT:
        raise ValueError(f"input signals must be uint8 [N, {INPUT_SIGNAL_COUNT}]")
    if not np.isin(input_signal_bytes, (FALSE_BYTE, TRUE_BYTE)).all():
        raise ValueError("input signal bytes must be only 0x00 or 0xFF")
    total_gates = int(sum(gates_per_layer))
    if len(gate_function_indices) != total_gates:
        raise ValueError(f"expected {total_gates} gate records, got {len(gate_function_indices)}")
    signals = input_signal_bytes
    first_gate_index_of_layer = 0
    previous_signal_count = INPUT_SIGNAL_COUNT
    for gates_in_layer in gates_per_layer:
        layer_slice = slice(first_gate_index_of_layer, first_gate_index_of_layer + gates_in_layer)
        layer_input_a = input_a_signal_indices[layer_slice]
        layer_input_b = input_b_signal_indices[layer_slice]
        if layer_input_a.max() >= previous_signal_count or layer_input_b.max() >= previous_signal_count:
            raise ValueError("gate reads a signal that does not exist yet")
        input_a_bytes = signals[:, layer_input_a]
        input_b_bytes = signals[:, layer_input_b]
        layer_functions = gate_function_indices[layer_slice]
        layer_output = np.zeros((signals.shape[0], gates_in_layer), dtype=np.uint8)
        for function_index in range(NUMBER_OF_GATE_FUNCTIONS):
            selected = np.nonzero(layer_functions == function_index)[0]
            if selected.size:
                layer_output[:, selected] = apply_gate_function_bytes(
                    function_index, input_a_bytes[:, selected], input_b_bytes[:, selected]
                )
        signals = np.concatenate([signals, layer_output], axis=1)
        previous_signal_count = signals.shape[1]
        first_gate_index_of_layer += gates_in_layer
    return signals[:, previous_signal_count - gates_per_layer[-1] :]


def class_true_counts_from_output_bytes(output_bytes: np.ndarray, number_of_classes: int) -> np.ndarray:
    """Counts of 0xFF outputs per class group. Output gates are split into equal contiguous groups."""
    number_of_outputs = output_bytes.shape[1]
    if number_of_outputs % number_of_classes:
        raise ValueError(f"{number_of_outputs} outputs do not split into {number_of_classes} equal groups")
    grouped = (output_bytes == TRUE_BYTE).reshape(output_bytes.shape[0], number_of_classes, -1)
    return grouped.sum(axis=2).astype(np.int64)


def predict_class_first_maximum_wins(class_true_counts: np.ndarray) -> np.ndarray:
    return np.argmax(class_true_counts, axis=1)
