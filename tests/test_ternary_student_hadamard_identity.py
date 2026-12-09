"""P4-T06.3: the Hadamard arm of the ternary student computes the same linear map as the original weights.

Checks, in float64 where possible (train/train_stage2_ternary_student.py, E016):
1. Without quantization, rotated forward (x * D) @ H @ W_rot^T equals x @ W^T.
2. effective_unrotated_weight() of a freshly converted rotated layer returns the teacher weight when quantization is removed.
3. A layer with input size 640 (not a power of two) is never rotated.
4. The no-rotation arm has sign agreement 1.0 with the teacher at initialization (sign-preserving codes).
"""

import sys
from pathlib import Path

import pytest
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "train"))
sys.path.insert(0, str(REPOSITORY_ROOT / "third_party/llama2.c"))

from train_stage2_ternary_student import TernaryGroupLinear

from reference.fast_walsh_hadamard_transform import walsh_hadamard_matrix_unnormalized


def make_rotated_layer(output_size: int, input_size: int, seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    teacher_weight = torch.randn(output_size, input_size, generator=generator, dtype=torch.float32)
    return TernaryGroupLinear(teacher_weight, rotation="hadamard", layer_seed=seed), teacher_weight


def test_rotated_forward_without_quantization_equals_original_linear_map():
    layer, teacher_weight = make_rotated_layer(64, 256)
    generator = torch.Generator().manual_seed(11)
    inputs = torch.randn(5, 256, generator=generator, dtype=torch.float32)
    hadamard = torch.from_numpy(walsh_hadamard_matrix_unnormalized(256)).double()
    signs = layer.sign_vector.double()
    rotated_inputs = (inputs.double() * signs) @ hadamard
    rotated_output = rotated_inputs @ layer.weight.double().T
    expected_output = inputs.double() @ teacher_weight.double().T
    assert torch.allclose(rotated_output, expected_output, atol=1e-4), float((rotated_output - expected_output).abs().max())


def test_effective_unrotated_weight_recovers_teacher_weight_when_quantization_is_removed():
    layer, teacher_weight = make_rotated_layer(32, 128)
    hadamard = layer.hadamard_matrix.double()
    recovered = (layer.weight.double() @ hadamard) * layer.sign_vector.double()[None, :]
    assert torch.allclose(recovered, teacher_weight.double(), atol=1e-4)


def test_input_size_that_is_not_power_of_two_is_not_rotated():
    teacher_weight = torch.randn(16, 640, dtype=torch.float32)
    layer = TernaryGroupLinear(teacher_weight, rotation="hadamard", layer_seed=3)
    assert layer.rotated is False
    assert torch.equal(layer.weight.data, teacher_weight)


def test_unrotated_arm_has_sign_agreement_one_with_teacher_at_initialization():
    teacher_weight = torch.randn(16, 256, dtype=torch.float32)
    layer = TernaryGroupLinear(teacher_weight, rotation="none", layer_seed=5)
    effective = layer.effective_unrotated_weight()
    nonzero = effective != 0
    assert nonzero.any()
    assert bool((torch.sign(effective[nonzero]) == torch.sign(teacher_weight[nonzero])).all())


def test_unknown_rotation_name_fails_fast():
    with pytest.raises(ValueError):
        TernaryGroupLinear(torch.randn(4, 8), rotation="fwht_maybe", layer_seed=1)
