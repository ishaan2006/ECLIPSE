import pytest
import torch

from tools.ffn_observatory.research.saliency import (
    UnsupportedSaliencyError,
    input_saliency,
)
from tools.ffn_observatory.research.teacher_student import centered_linear_cka, teacher_student_kl


def test_input_saliency_matches_analytic_gradient_and_clears_parameter_grads():
    embedding = torch.nn.Embedding(3, 2, dtype=torch.float64)
    with torch.no_grad():
        embedding.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64))
    result = input_saliency(
        embedding,
        torch.tensor([1]),
        lambda values: (values * torch.tensor([2.0, -1.0], dtype=torch.float64)).sum(),
    )
    assert torch.equal(result.embedding_gradients, torch.tensor([[2.0, -1.0]], dtype=torch.float64))
    assert torch.equal(result.gradient_times_embedding, torch.tensor([[6.0, -4.0]], dtype=torch.float64))
    assert embedding.weight.grad is None


def test_integer_adapter_is_explicitly_unsupported():
    with pytest.raises(UnsupportedSaliencyError, match="integer adapter"):
        input_saliency(torch.nn.Embedding(2, 2), torch.tensor([0]), lambda x: x.sum(), adapter_kind="integer")


def test_kl_matches_hand_calculation_and_identical_distribution_is_zero():
    teacher = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    student = torch.tensor([[torch.log(torch.tensor(3.0)), 0.0]], dtype=torch.float64)
    result = teacher_student_kl(
        teacher,
        student,
        teacher_tokenizer_id="same",
        student_tokenizer_id="same",
        teacher_context_ids=torch.tensor([[4]]),
        student_context_ids=torch.tensor([[4]]),
    )
    # P_t=(1/2,1/2), P_s=(3/4,1/4): 1/2 log(2/3) + 1/2 log(2).
    expected = 0.5 * torch.log(torch.tensor(2 / 3, dtype=torch.float64)) + 0.5 * torch.log(torch.tensor(2.0, dtype=torch.float64))
    assert torch.allclose(result.per_position, expected.reshape(1), atol=1e-12)
    equal = teacher_student_kl(
        teacher, teacher, teacher_tokenizer_id="same", student_tokenizer_id="same",
        teacher_context_ids=torch.tensor([[4]]), student_context_ids=torch.tensor([[4]])
    )
    assert torch.allclose(equal.per_position, torch.zeros(1, dtype=torch.float64), atol=1e-12)


def test_kl_rejects_context_and_tokenizer_mismatch_without_mapping():
    logits = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="token contexts differ"):
        teacher_student_kl(
            logits, logits, teacher_tokenizer_id="a", student_tokenizer_id="a",
            teacher_context_ids=torch.tensor([[1]]), student_context_ids=torch.tensor([[2]])
        )
    with pytest.raises(ValueError, match="explicit tokenizer_mapping"):
        teacher_student_kl(
            logits, logits, teacher_tokenizer_id="a", student_tokenizer_id="b",
            teacher_context_ids=torch.tensor([[1]]), student_context_ids=torch.tensor([[1]])
        )


def test_cka_self_and_orthogonal_transform_are_one_and_constant_is_undefined():
    values = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    same = centered_linear_cka(values, values, first_layer="l1", second_layer="l1")
    rotated = centered_linear_cka(values, values @ rotation, first_layer="l1", second_layer="l2")
    assert same.status == rotated.status == "defined"
    assert torch.allclose(same.value, torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(rotated.value, torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    constant = centered_linear_cka(torch.ones(4, 2), values, first_layer="constant", second_layer="varying")
    assert constant.status == "undefined_degenerate"
    assert constant.value is None


def test_cka_rejects_incompatible_observation_alignment():
    values = torch.arange(8, dtype=torch.float64).reshape(4, 2)
    with pytest.raises(ValueError, match="observation IDs differ"):
        centered_linear_cka(
            values, values, first_layer="a", second_layer="b",
            first_observation_ids=("a", "b", "c", "d"),
            second_observation_ids=("a", "b", "c", "x"),
        )
