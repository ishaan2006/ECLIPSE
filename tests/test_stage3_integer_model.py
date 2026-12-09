"""Small hand-checked vectors for Stage 3 full-model integer primitives."""
import numpy as np

from reference.stage3_integer_model import IntegerStage3Model, _clip, _requant
from reference.stage3_integer_ops import top_k_mask
from reference.stage3_shift_requantization import divide_round_half_up_away_from_zero


def test_integer_rounding_clamps_and_ties_are_explicit():
    assert _requant(5, 1) == 3
    assert _requant(-5, 1) == -3
    assert _clip(200) == 127
    assert _clip(-200) == -128
    assert divide_round_half_up_away_from_zero(-7, 2) == -4


def test_top32_boundary_ties_choose_lowest_indices():
    values = [10] * 40 + [0] * 216
    mask = top_k_mask(values, 32)
    assert sum(mask) == 32
    assert mask[:32] == [1] * 32
    assert mask[32:40] == [0] * 8




def test_integer_linear_uses_exported_weight_shift_exactly():
    model = IntegerStage3Model.__new__(IntegerStage3Model)
    model.p = {"fixture": ({}, {"weights": np.asarray([[2, -2], [1, 1]], dtype=np.int8),
                             "shift": np.asarray([1], dtype=np.uint8)})}
    # Q7 input [64,-64] is [0.5,-0.5]. W has Q1 scale.
    assert model._linear("fixture", np.asarray([64, -64], dtype=np.int16)).tolist() == [128, 0]


def test_router_ties_select_expert_zero_and_mlp_residual_is_preserved():
    model = IntegerStage3Model.__new__(IntegerStage3Model)
    model.config = {"width": 256}
    model.p = {}
    def record(name, weight):
        model.p[name] = ({}, {"weights": weight, "shift": np.asarray([0], dtype=np.uint8)})
    record("mlps.0.router", np.zeros((4, 256), dtype=np.int8))
    for expert in range(4):
        record(f"mlps.0.up.{expert}", np.zeros((256, 256), dtype=np.int8))
        record(f"mlps.0.down.{expert}", np.zeros((256, 256), dtype=np.int8))
    x = 200 + (np.arange(256, dtype=np.int16) % 100)
    result = model._mlp_one(x, 0)
    assert np.array_equal(result, x)
    assert int(result.max()) > 127


def test_model_rejects_unsupported_or_missing_architecture():
    model = IntegerStage3Model.__new__(IntegerStage3Model)
    model.config = {"vocab_size": 1024, "width": 256}
    model.p = {}
    try:
        model._check_parameter_shapes()
    except ValueError as error:
        assert "token_embedding" in str(error)
    else:
        raise AssertionError("missing exported parameters must fail loudly")


def test_topk_ranks_before_saturation():
    model = IntegerStage3Model.__new__(IntegerStage3Model)
    captured = {}
    def linear(name, x, **kwargs):
        if name.endswith("router"):
            return np.zeros(4, dtype=np.int16)
        if ".up." in name:
            return np.arange(256, dtype=np.int16) + 1000
        captured["hidden"] = x.copy()
        return np.zeros(256, dtype=np.int16)
    model._linear = linear
    model._mlp_one(np.zeros(256, dtype=np.int16), 0)
    # Every candidate saturates at 255; the largest *preclipped* 32 still win.
    assert np.flatnonzero(captured["hidden"]).tolist() == list(range(224, 256))
    assert captured["hidden"][224:].tolist() == [255] * 32
