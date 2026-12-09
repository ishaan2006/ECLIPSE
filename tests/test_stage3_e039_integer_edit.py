"""[host-int] Fixed 20-prompt parity for the Stage 3 edited-code expert path."""
import zlib

import numpy as np
import torch

from reference.stage3_integer_ops import relu_squared_expert
from train.stage3_model import SequenceRoutedExpertMLP

FIXED_PROMPTS = (
    "what is 13 plus 29", "what is 44 minus 17", "what is 6 times 8",
    "convert 90000 milliliters to liters", "how many yards are in 828 inches",
    "what is 3413 times 8815", "what is 263 plus 975", "what is 366 minus 771",
    "evaluate (55+91)/16", "what is 7 times 19", "convert 240 centimeters to meters",
    "what is 108 divided by 9", "what is 81 minus 46", "what is 17 plus 35",
    "how many feet are in 96 inches", "what is 12 times 12", "what is 91 plus 8",
    "what is 1000 minus 27", "convert 4500 milliliters to liters", "what is 15 times 23",
)


def _prompt_integer_vector(prompt: str) -> np.ndarray:
    prompt_hash = zlib.crc32(prompt.encode("ascii"))
    return np.asarray([8 if (prompt_hash >> (index % 32)) & 1 else 0 for index in range(256)], dtype=np.int16)


def test_twenty_fixed_prompts_integer_reference_matches_qat_expert():
    up_codes = torch.zeros((256, 256), dtype=torch.float32)
    up_codes[:32, :32] = torch.eye(32)
    down_codes = torch.eye(256)
    direction = torch.zeros(256)
    direction[0] = 1.0
    edited_column = down_codes[:, 0] - 0.5 * torch.dot(direction, down_codes[:, 0]) * direction
    edited_codes = down_codes.clone()
    edited_codes[:, 0] = torch.round(edited_column)
    assert int((edited_codes != down_codes).sum().item()) == 1
    qat = SequenceRoutedExpertMLP(width=256, hidden_size=256, expert_count=1, top_k=32, qat=True).eval()
    with torch.no_grad():
        qat.router.weight.zero_()
        qat.up[0].weight.copy_(up_codes)
        qat.down[0].weight.copy_(edited_codes)
        for module in (qat.router, qat.up[0], qat.down[0]):
            module.frozen_shift.fill_(0)

    for prompt in FIXED_PROMPTS:
        input_int = _prompt_integer_vector(prompt)
        input_qat = torch.tensor(input_int.astype(np.float32) / 64.0).reshape(1, 1, 256)
        with torch.no_grad():
            hidden = qat._apply_relu2_and_topk(qat.up[0](input_qat))
            qat_output_scaled = qat.down[0](hidden)[0, 0] * 64.0
        reference_output = relu_squared_expert(
            input_int.tolist(),
            [(up_codes.to(torch.int16).numpy(), edited_codes.to(torch.int16).numpy())],
            [1],
            top_k=32,
        )
        quantized_qat_output = torch.round(qat_output_scaled).clamp(-128, 127).to(torch.int16).tolist()
        assert quantized_qat_output == reference_output, prompt
