"""P4-T01 host checks for compiler/eclipse_compile.py: rule table, shape checks, generated header, weights AppVar."""

import json
from pathlib import Path

import numpy as np
import pytest

from compiler.eclipse_compile import (
    KERNEL_ID_DENSE_INT8_ACCUMULATORS,
    KERNEL_ID_DENSE_INT8_REQUANT_RELU,
    choose_kernel_for_layer,
    compile_model_to_calculator_build,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
MODEL_JSON_PATH = REPOSITORY_ROOT / "models/mnist_int8_mlp/mnist_int8_mlp.eclipse.json"
MODEL_BLOB_PATH = REPOSITORY_ROOT / "models/mnist_int8_mlp/mnist_int8_mlp.eclipse.bin"


def hidden_layer(**overrides):
    layer = {
        "layer_name": "h",
        "layer_type": "dense_int8",
        "input_shape": [4],
        "output_shape": [2],
        "tensors": [{"tensor_name": "weights", "dtype": "int8", "shape": [2, 4], "blob_offset_bytes": 0,
                     "blob_length_bytes": 8, "fixed_point_fractional_bits": 0}],
        "requantization": {"multiplier_uint8": 3, "shift_bits": 4, "apply_relu": True},
    }
    layer.update(overrides)
    return layer


def test_rule_table_picks_requant_for_hidden_and_accumulators_for_last():
    assert choose_kernel_for_layer(hidden_layer(), is_last_layer=False) == KERNEL_ID_DENSE_INT8_REQUANT_RELU
    last = hidden_layer()
    del last["requantization"]
    assert choose_kernel_for_layer(last, is_last_layer=True) == KERNEL_ID_DENSE_INT8_ACCUMULATORS


def test_rule_table_rejects_unknown_layer_type_and_misplaced_requantization():
    with pytest.raises(ValueError, match="no kernel for layer_type"):
        choose_kernel_for_layer(hidden_layer(layer_type="conv2d"), is_last_layer=False)
    last_with_requantization = hidden_layer()
    with pytest.raises(ValueError, match="last layer must have no requantization"):
        choose_kernel_for_layer(last_with_requantization, is_last_layer=True)
    last_without = hidden_layer()
    del last_without["requantization"]
    with pytest.raises(ValueError, match="hidden layers must have it"):
        choose_kernel_for_layer(last_without, is_last_layer=False)


def test_rule_table_rejects_non_relu_requantization():
    layer = hidden_layer(requantization={"multiplier_uint8": 3, "shift_bits": 4, "apply_relu": False})
    with pytest.raises(ValueError, match="only ReLU"):
        choose_kernel_for_layer(layer, is_last_layer=False)


def test_compiler_writes_header_and_weights_for_the_mnist_model(tmp_path):
    manifest = compile_model_to_calculator_build(MODEL_JSON_PATH, MODEL_BLOB_PATH, tmp_path)
    header = (tmp_path / "eclipse_model_layers.h").read_text()
    assert "#define ECLIPSE_NUMBER_OF_LAYERS 3" in header
    assert "#define ECLIPSE_WEIGHTS_FIRST_BYTES_EXPECTED {0xFC, 0xF2, 0xDD, 0xC9}" in header
    assert "{1, 256, 64, 0, 157, 16}" in header
    assert "{2, 64, 10, 20480, 0, 1}" in header
    assert (tmp_path / "ECLWGT.8xv").stat().st_size > 21120
    weights_bytes = (tmp_path / "ECLWGT.bin").read_bytes()
    blob = MODEL_BLOB_PATH.read_bytes()
    assert weights_bytes == blob[: len(weights_bytes)]
    assert manifest["weights_appvar"]["raw_bytes"] == 21120
    assert json.loads((tmp_path / "manifest.json").read_text())["model_name"] == "mnist_int8_mlp"
    assert np.frombuffer(weights_bytes, dtype=np.int8)[0] == -4


def test_compiler_rejects_shape_mismatch_between_layers(tmp_path):
    metadata = json.loads(MODEL_JSON_PATH.read_text())
    metadata["layers"][1]["input_shape"] = [63]
    broken_json = tmp_path / "broken.eclipse.json"
    broken_json.write_text(json.dumps(metadata))
    (tmp_path / "broken.eclipse.bin").write_bytes(MODEL_BLOB_PATH.read_bytes())
    with pytest.raises(ValueError, match=r"input_shape \[63\]"):
        compile_model_to_calculator_build(broken_json, tmp_path / "broken.eclipse.bin", tmp_path / "out")
