"""R10 direct logit attribution: analytic toy decomposition, Stage 3-shaped reconstruction, copy and bias terms.

Expected values in the toy tests are computed here with numpy in float64 directly from the toy's weights, not by
calling the implementation. Tolerances: toy float32 forward passes are compared at 1e-5 logit units; the declared
implementation tolerance is ``RECONSTRUCTION_ABSOLUTE_TOLERANCE`` (1e-4).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from torch import nn

from tools.ffn_observatory.research.component_capture import (
    CAPTURE_MODULE_OUTPUT,
    CAPTURE_RESIDUAL_DELTA,
    ComponentRegistry,
    ComponentSite,
    HeadPlan,
    build_stage3_component_registry,
    component_capture,
)
from tools.ffn_observatory.research.logit_attribution import (
    RECONSTRUCTION_ABSOLUTE_TOLERANCE,
    ReconstructionToleranceError,
    assert_reconstruction_within_tolerance,
    attribute_logits,
    attribute_margin,
    decompose_logits_from_trace,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel

TOY_TOLERANCE = 1e-5


class ResidualLinear(nn.Module):
    """Residual block returning ``x + x @ W^T`` with a fixed, hand-chosen weight."""

    def __init__(self, weight: list[list[float]]) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor(weight, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.linear(values)


class ToyResidualModel(nn.Module):
    """Embedding -> one residual mixer -> one residual FFN -> RMSNorm -> dense head with bias."""

    EMBEDDING = ((1.0, 0.0), (0.0, 2.0), (1.0, 1.0), (-1.0, 0.5))
    MIXER = ((0.0, 1.0), (1.0, 0.0))  # swap coordinates
    FFN = ((0.5, 0.0), (0.0, 0.0))  # scales the first coordinate only
    NORM_GAIN = (1.0, 2.0)
    NORM_EPS = 1e-6
    HEAD = ((1.0, 0.0), (0.0, 1.0), (1.0, -1.0), (0.5, 0.5))
    HEAD_BIAS = (0.1, -0.2, 0.3, 0.0)

    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(4, 2)
        with torch.no_grad():
            self.token_embedding.weight.copy_(torch.tensor(self.EMBEDDING, dtype=torch.float32))
        self.mixer = ResidualLinear(self.MIXER)
        self.ffn = ResidualLinear(self.FFN)
        self.final_norm = nn.RMSNorm(2, eps=self.NORM_EPS)
        with torch.no_grad():
            self.final_norm.weight.copy_(torch.tensor(self.NORM_GAIN, dtype=torch.float32))
        self.dense_head = nn.Linear(2, 4, bias=True)
        with torch.no_grad():
            self.dense_head.weight.copy_(torch.tensor(self.HEAD, dtype=torch.float32))
            self.dense_head.bias.copy_(torch.tensor(self.HEAD_BIAS, dtype=torch.float32))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        values = self.token_embedding(token_ids)
        values = self.mixer(values)
        values = self.ffn(values)
        return self.dense_head(self.final_norm(values))


def toy_registry(model: ToyResidualModel) -> ComponentRegistry:
    sites = {
        "embedding": ComponentSite("embedding", "embedding", None, model.token_embedding, CAPTURE_MODULE_OUTPUT),
        "layer:0/mixer": ComponentSite("layer:0/mixer", "attention_mixer", 0, model.mixer, CAPTURE_RESIDUAL_DELTA),
        "layer:0/ffn": ComponentSite("layer:0/ffn", "routed_ffn", 0, model.ffn, CAPTURE_RESIDUAL_DELTA),
    }
    head = HeadPlan(
        final_norm=model.final_norm,
        class_head=None,
        token_head=None,
        dense_head=model.dense_head,
        copy_gate=None,
        copy_operator_scalar=0.0,
    )
    return ComponentRegistry(architecture_id="toy-residual-test-v1", sites=sites, unsupported_sites={}, head=head)


def numpy_reference_logits(tokens: list[int]) -> np.ndarray:
    """Independent float64 reference: hand-applies the toy's residual blocks, norm and head. Shape [len, 4]."""
    embedding = np.array(ToyResidualModel.EMBEDDING, dtype=np.float64)
    mixer = np.array(ToyResidualModel.MIXER, dtype=np.float64)
    ffn = np.array(ToyResidualModel.FFN, dtype=np.float64)
    gain = np.array(ToyResidualModel.NORM_GAIN, dtype=np.float64)
    head = np.array(ToyResidualModel.HEAD, dtype=np.float64)
    bias = np.array(ToyResidualModel.HEAD_BIAS, dtype=np.float64)
    results = []
    for token in tokens:
        state = embedding[token].copy()
        state = state + (state @ mixer.T)
        state = state + (state @ ffn.T)
        scale = 1.0 / np.sqrt(np.mean(state**2) + ToyResidualModel.NORM_EPS)
        results.append(head @ (state * scale * gain) + bias)
    return np.stack(results)


def toy_component_terms(token: int, target: int) -> dict[str, float]:
    """Analytic component terms for the toy: W[target] . (c_i * s * g), with c_i the hand-computed increments."""
    embedding = np.array(ToyResidualModel.EMBEDDING, dtype=np.float64)
    mixer = np.array(ToyResidualModel.MIXER, dtype=np.float64)
    ffn = np.array(ToyResidualModel.FFN, dtype=np.float64)
    gain = np.array(ToyResidualModel.NORM_GAIN, dtype=np.float64)
    head_row = np.array(ToyResidualModel.HEAD[target], dtype=np.float64)
    increment_embedding = embedding[token]
    increment_mixer = increment_embedding @ mixer.T
    after_mixer = increment_embedding + increment_mixer
    increment_ffn = after_mixer @ ffn.T
    residual = after_mixer + increment_ffn
    scale = 1.0 / np.sqrt(np.mean(residual**2) + ToyResidualModel.NORM_EPS)
    return {
        "embedding": float(head_row @ (increment_embedding * scale * gain)),
        "layer:0/mixer": float(head_row @ (increment_mixer * scale * gain)),
        "layer:0/ffn": float(head_row @ (increment_ffn * scale * gain)),
    }


def test_toy_hand_arithmetic_matches_independent_reference():
    # Token 0 at position 0: embedding [1,0]; mixer swap gives delta [0,1]; FFN gives delta [0.5,0];
    # residual [1.5,1]. These numbers are checked by hand here before any implementation runs.
    expected_residual = np.array([1.5, 1.0])
    model = ToyResidualModel()
    with torch.no_grad():
        after_ffn = model.ffn(model.mixer(model.token_embedding(torch.tensor([[0]]))))[0, 0].double().numpy()
    assert np.allclose(after_ffn, expected_residual, atol=1e-6)
    reference = numpy_reference_logits([0])[0]
    with torch.no_grad():
        observed = model(torch.tensor([[0]]))[0, 0].double().numpy()
    assert np.allclose(observed, reference, atol=TOY_TOLERANCE)


def test_toy_components_and_bias_reconstruct_logits_exactly_with_analytic_terms():
    model = ToyResidualModel()
    registry = toy_registry(model)
    tokens = torch.tensor([[0, 3]])
    queries = [(0, target) for target in range(4)] + [(1, target) for target in range(4)]
    report = attribute_logits(model, registry, tokens, queries, tolerance=RECONSTRUCTION_ABSOLUTE_TOLERANCE)
    assert_reconstruction_within_tolerance(report)
    assert report.normaliser_identity_max_abs_error < TOY_TOLERANCE
    assert report.residual_identity_max_abs_error < TOY_TOLERANCE
    reference = numpy_reference_logits([0, 3])
    for row in report.rows:
        # Observed logits equal the independent float64 reference.
        assert row.observed_logit == pytest.approx(reference[row.position, row.target_token_id], abs=TOY_TOLERANCE)
        # Each component term equals the analytic value W[target] . (c_i * s * g) for the token at that position.
        token = int(tokens[0, row.position])
        analytic = toy_component_terms(token, row.target_token_id)
        for site_id, expected in analytic.items():
            assert row.components[site_id].total == pytest.approx(expected, abs=TOY_TOLERANCE)
            assert row.components[site_id].class_part_status == "not_class_factored"
            assert row.components[site_id].class_part is None  # dense head: no class part, not zero
        # Bias is an explicit term equal to the head bias for that token, not spread across components.
        assert row.bias == pytest.approx(ToyResidualModel.HEAD_BIAS[row.target_token_id], abs=1e-6)  # float32 storage
        assert row.bias_status == "present"
        # Copy operator is structurally absent in the toy: None, not 0.0.
        assert row.copy_boost is None and row.copy_status == "absent_by_architecture"
        # Components + bias + remainder reproduce the observed logit.
        assert row.reconstructed_logit + row.remainder == pytest.approx(row.observed_logit, abs=1e-12)
        assert abs(row.remainder) < TOY_TOLERANCE


def test_toy_wrong_final_norm_gain_is_caught_as_visible_remainder():
    # Adversarial: the captured forward pass is correct, but the decomposition is built with a norm whose gain
    # differs from the model's. The component sum then misses the observed logits, the remainder is visible,
    # and the tolerance check fails closed.
    model = ToyResidualModel()
    registry = toy_registry(model)
    wrong_norm = nn.RMSNorm(2, eps=ToyResidualModel.NORM_EPS)
    with torch.no_grad():
        wrong_norm.weight.copy_(torch.tensor([1.0, 1.0], dtype=torch.float32))
    wrong_registry = dataclasses.replace(registry, head=dataclasses.replace(registry.head, final_norm=wrong_norm))
    tokens = torch.tensor([[0]])
    with component_capture(model, registry) as trace:
        observed = model(tokens)
    report = decompose_logits_from_trace(trace, wrong_registry, tokens, observed, [(0, 0), (0, 2)])
    assert max(abs(row.remainder) for row in report.rows) > 0.1
    with pytest.raises(ReconstructionToleranceError, match="does not account for the observed logit"):
        assert_reconstruction_within_tolerance(report)


def test_null_versus_zero_terms_are_distinct_in_the_report():
    model = ToyResidualModel()
    report = attribute_logits(model, toy_registry(model), torch.tensor([[2]]), [(0, 1)])
    payload = report.to_json_dict()["rows"][0]
    assert payload["copy_boost"] is None
    assert payload["components"]["layer:0/ffn"]["class_part"] is None
    assert payload["bias"] == pytest.approx(ToyResidualModel.HEAD_BIAS[1])
    # A genuinely zero FFN increment is recorded as 0.0 with its status, not as absent.
    zero_model = ToyResidualModel()
    with torch.no_grad():
        zero_model.ffn.linear.weight.zero_()
    zero_report = attribute_logits(zero_model, toy_registry(zero_model), torch.tensor([[2]]), [(0, 1)])
    zero_ffn = zero_report.rows[0].components["layer:0/ffn"]
    assert zero_ffn.total == 0.0 and zero_ffn.class_part is None
    assert zero_report.rows[0].components["layer:0/ffn"].token_part == 0.0


def test_bias_is_reported_separately_and_zero_bias_is_present_not_absent():
    model = ToyResidualModel()
    report = attribute_logits(model, toy_registry(model), torch.tensor([[0]]), [(0, 3)])
    row = report.rows[0]
    assert row.bias == 0.0 and row.bias_status == "present"  # HEAD_BIAS[3] is an explicit zero
    assert_reconstruction_within_tolerance(report)


def test_partial_trace_and_bad_queries_are_refused():
    model = ToyResidualModel()
    registry = toy_registry(model)
    with component_capture(model, registry, site_ids=["embedding"]) as trace:
        observed = model(torch.tensor([[0]]))
    with pytest.raises(ValueError, match="partial trace"):
        decompose_logits_from_trace(trace, registry, torch.tensor([[0]]), observed, [(0, 0)])
    with component_capture(model, registry) as full_trace:
        observed = model(torch.tensor([[0]]))
    with pytest.raises(ValueError, match="outside"):
        decompose_logits_from_trace(full_trace, registry, torch.tensor([[0]]), observed, [(1, 0)])
    with pytest.raises(ValueError, match="outside"):
        decompose_logits_from_trace(full_trace, registry, torch.tensor([[0]]), observed, [(0, 4)])
    with pytest.raises(ValueError, match=r"\[1, T\]"):
        attribute_logits(model, registry, torch.tensor([[0], [1]]), [(0, 0)])
    with pytest.raises(ValueError, match="at least one"):
        attribute_logits(model, registry, torch.tensor([[0]]), [])


def test_margin_attribution_splits_gold_minus_wrong_and_cancels_same_class_terms():
    model = ToyResidualModel()
    report = attribute_logits(model, toy_registry(model), torch.tensor([[0]]), [(0, 0), (0, 2)])
    margin = attribute_margin(report.rows[0], report.rows[1])
    expected_observed = report.rows[0].observed_logit - report.rows[1].observed_logit
    assert margin.observed_margin == pytest.approx(expected_observed, abs=1e-12)
    assert margin.same_class is None  # dense head: class membership is not defined
    assert margin.class_part_margins is None
    assert margin.bias_margin == pytest.approx(ToyResidualModel.HEAD_BIAS[0] - ToyResidualModel.HEAD_BIAS[2])
    assert margin.copy_margin is None
    assert abs(margin.remainder_margin) < TOY_TOLERANCE
    with pytest.raises(ValueError, match="same position"):
        attribute_margin(report.rows[0], dataclasses.replace(report.rows[1], position=1))


@pytest.fixture(scope="module")
def stage3_class_factored_copy_model() -> Stage3LanguageModel:
    config = Stage3Config(
        vocab_size=1024,
        width=32,
        num_layers=3,
        layer_types=("mingru", "attn", "mingru"),
        kv_dim=8,
        expert_hidden=16,
        expert_count=2,
        top_k_mask=4,
        shared_anchor_units=0,
        class_factored_head=True,
        use_copy_operator=True,
        copy_operator_scalar=1.5,
        qat=True,
        max_seq_len=16,
    )
    torch.manual_seed(3)
    model = Stage3LanguageModel(config)
    model.eval()
    return model


TOKENS = torch.tensor([[1, 5, 9, 5, 33, 7]])


def test_stage3_shaped_class_factored_copy_model_reconstructs_within_tolerance(stage3_class_factored_copy_model):
    model = stage3_class_factored_copy_model
    registry = build_stage3_component_registry(model)
    queries = [(position, target) for position in range(TOKENS.shape[1]) for target in (5, 33, 34, 65, 900)]
    report = attribute_logits(model, registry, TOKENS, queries)
    assert_reconstruction_within_tolerance(report)
    assert report.max_abs_remainder() < RECONSTRUCTION_ABSOLUTE_TOLERANCE
    assert report.normaliser_identity_max_abs_error < RECONSTRUCTION_ABSOLUTE_TOLERANCE
    for row in report.rows:
        assert row.class_index == row.target_token_id // 32
        assert row.bias_status == "absent_by_architecture" and row.bias is None  # PowerOfTwo heads have no bias
        for term in row.components.values():
            assert term.class_part_status == "class_factored"
            assert term.class_part is not None


def test_stage3_copy_boost_is_zero_for_unseen_tokens_and_positive_for_seen_ones(stage3_class_factored_copy_model):
    model = stage3_class_factored_copy_model
    registry = build_stage3_component_registry(model)
    # Position 2 has seen tokens {1, 5, 9}. Token 900 has not appeared yet: presence 0 -> boost exactly 0.0 (present).
    report = attribute_logits(model, registry, TOKENS, [(2, 900), (2, 9)])
    unseen, seen = report.rows
    assert unseen.copy_boost == 0.0 and unseen.copy_status == "present"
    assert seen.copy_boost is not None and 0.0 < seen.copy_boost < 1.5
    assert 0.0 < seen.copy_boost / 1.5 < 1.0  # gate is a sigmoid output, so boost / scalar lies in (0, 1)
    assert_reconstruction_within_tolerance(report)


def test_stage3_copy_scalar_mismatch_is_visible_and_fails_closed(stage3_class_factored_copy_model):
    # Adversarial: the declared copy scalar disagrees with the model. The copy term is then wrong and the
    # remainder is large; the report must show it and the tolerance check must refuse it.
    model = stage3_class_factored_copy_model
    registry = build_stage3_component_registry(model)
    mismatched = dataclasses.replace(registry, head=dataclasses.replace(registry.head, copy_operator_scalar=0.0))
    report = attribute_logits(model, mismatched, TOKENS, [(4, 33)])
    assert abs(report.rows[0].remainder) > 0.1
    with pytest.raises(ReconstructionToleranceError):
        assert_reconstruction_within_tolerance(report)


def test_stage3_without_copy_operator_reports_absent_copy_not_zero():
    config = Stage3Config(
        vocab_size=1024,
        width=32,
        num_layers=2,
        layer_types=("mingru", "mingru"),
        kv_dim=8,
        expert_hidden=16,
        expert_count=2,
        top_k_mask=4,
        shared_anchor_units=0,
        class_factored_head=True,
        use_copy_operator=False,
        qat=False,
        max_seq_len=16,
    )
    torch.manual_seed(5)
    model = Stage3LanguageModel(config).eval()
    report = attribute_logits(model, build_stage3_component_registry(model), TOKENS, [(3, 5)])
    row = report.rows[0]
    assert row.copy_boost is None and row.copy_status == "absent_by_architecture"
    assert row.bias is None and row.bias_status == "absent_by_architecture"
    assert_reconstruction_within_tolerance(report)


def test_stage3_dense_head_reconstructs_and_marks_class_parts_not_applicable():
    config = Stage3Config(
        vocab_size=64,
        width=32,
        num_layers=2,
        layer_types=("attn", "mingru"),
        kv_dim=8,
        expert_hidden=16,
        expert_count=2,
        top_k_mask=4,
        shared_anchor_units=4,
        class_factored_head=False,
        use_copy_operator=True,
        qat=True,
        max_seq_len=16,
    )
    torch.manual_seed(9)
    model = Stage3LanguageModel(config).eval()
    tokens = torch.tensor([[1, 2, 1, 40, 7]])
    report = attribute_logits(model, build_stage3_component_registry(model), tokens, [(4, 1), (4, 40), (1, 2)])
    assert_reconstruction_within_tolerance(report)
    for row in report.rows:
        assert row.class_index is None
        assert all(term.class_part is None for term in row.components.values())
        assert all(term.class_part_status == "not_class_factored" for term in row.components.values())
    # Recorded as null in the serialized report, never as a fabricated zero class part.
    assert report.to_json_dict()["rows"][0]["components"]["layer:0/mixer"]["class_part"] is None


def test_attribution_leaves_model_outputs_and_state_unchanged(stage3_class_factored_copy_model):
    model = stage3_class_factored_copy_model
    registry = build_stage3_component_registry(model)
    with torch.no_grad():
        before = model(TOKENS).clone()
    attribute_logits(model, registry, TOKENS, [(0, 1), (5, 7)])
    with torch.no_grad():
        after = model(TOKENS)
    assert torch.equal(before, after)


def test_class_factored_same_class_margin_cancels_class_parts_exactly(stage3_class_factored_copy_model):
    # Tokens 33 (class 1, within 1) and 34 (class 1, within 2) share a class: the class parts cancel exactly.
    # Tokens 33 and 65 (class 2) do not, so at least one component carries a nonzero class-part margin.
    model = stage3_class_factored_copy_model
    registry = build_stage3_component_registry(model)
    report = attribute_logits(model, registry, TOKENS, [(4, 33), (4, 34), (4, 65)])
    same_class = attribute_margin(report.rows[0], report.rows[1])
    assert same_class.same_class is True
    assert same_class.class_part_margins is not None
    assert all(value == 0.0 for value in same_class.class_part_margins.values())
    assert abs(same_class.remainder_margin) < RECONSTRUCTION_ABSOLUTE_TOLERANCE
    cross_class = attribute_margin(report.rows[0], report.rows[2])
    assert cross_class.same_class is False
    assert any(abs(value) > 1e-6 for value in cross_class.class_part_margins.values())
    assert abs(cross_class.remainder_margin) < RECONSTRUCTION_ABSOLUTE_TOLERANCE
