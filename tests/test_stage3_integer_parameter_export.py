"""S3-T20.1: integer parameter export format and exact blob round-trip."""

import numpy as np

from compiler.export_stage3_integer_parameters import build_integer_parameter_ir
from reference.validate_eclipse_ir import read_tensor_as_numpy, validate_eclipse_ir


def test_integer_parameter_ir_uses_frozen_shift_and_validates_round_trip():
    state = {
        "token_embedding.weight": np.asarray([[0.0, 0.5, -1.0], [1.0, 0.0, -0.5]], dtype=np.float32),
        "sequence_mixers.0.gate_proj.weight": np.asarray([[0.25, -0.5], [0.0, 0.125]], dtype=np.float32),
        "sequence_mixers.0.gate_proj.frozen_shift": np.asarray(2, dtype=np.int32),
        "final_norm.weight": np.asarray([1.0, 0.75], dtype=np.float32),
    }
    metadata, blob = build_integer_parameter_ir(state, {"vocab_size": 2}, "fixture")
    validate_eclipse_ir(metadata, len(blob))
    layers = {layer["layer_name"]: layer for layer in metadata["layers"]}

    linear = layers["sequence_mixers.0.gate_proj"]
    linear_tensors = {tensor["tensor_name"]: tensor for tensor in linear["tensors"]}
    assert read_tensor_as_numpy(blob, linear_tensors["weights"]).tolist() == [[1, -2], [0, 0]]
    assert read_tensor_as_numpy(blob, linear_tensors["shift"]).tolist() == [2]

    norm = layers["final_norm"]
    q12 = read_tensor_as_numpy(blob, norm["tensors"][0])
    assert q12.tolist() == [4096, 3072]

    embedding = layers["token_embedding"]
    embedding_tensors = {tensor["tensor_name"]: tensor for tensor in embedding["tensors"]}
    codes = read_tensor_as_numpy(blob, embedding_tensors["weights"])
    scales = read_tensor_as_numpy(blob, embedding_tensors["row_scale_q16"])
    assert codes.shape == (2, 3)
    assert scales.shape == (2,)
    assert np.all(scales > 0)


def test_integer_parameter_export_rejects_missing_frozen_shift():
    state = {"layer.weight": np.ones((2, 2), dtype=np.float32)}
    try:
        build_integer_parameter_ir(state, {}, "bad")
    except ValueError as error:
        assert "unexported weight tensors" in str(error)
    else:
        raise AssertionError("a linear tensor without its frozen shift must fail")
