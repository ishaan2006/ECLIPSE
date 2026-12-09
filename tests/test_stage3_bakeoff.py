"""S3-T16 unit tests for Stage 3 sequence model, chat loss masks, and E031 winner selection."""

from __future__ import annotations

import torch

from compiler.estimate_kernel_cycles import estimate_stage3_architecture_ticks_32k_per_token
from train.run_e031_bakeoff import select_e031_winner
from train.run_e032_addons import FINAL_CONFIG_PATH, should_keep_addon
from train.stage3_model import Stage3Config, Stage3LanguageModel


def test_stage3_language_model_forward_and_shift_freeze_all_arms() -> None:
    for layer_types in (
        ("attn", "attn"),
        ("mingru", "attn"),
        ("mingru", "mingru"),
    ):
        cfg = Stage3Config(
            vocab_size=64,
            width=32,
            num_layers=2,
            layer_types=layer_types,
            kv_dim=16,
            expert_hidden=32,
            expert_count=2,
            top_k_mask=8,
            class_factored_head=False,
            qat=True,
            max_seq_len=16,
        )
        model = Stage3LanguageModel(cfg)
        tokens = torch.randint(0, 64, (2, 10))
        logits = model(tokens)
        assert logits.shape == (2, 10, 64)
        model.freeze_all_power_of_two_shifts()
        logits_frozen = model(tokens)
        assert torch.allclose(logits, logits_frozen, atol=1e-5)


def test_stage3_cost_estimator_and_winner_rule() -> None:
    ticks_hybrid = estimate_stage3_architecture_ticks_32k_per_token(num_layers=6, attention_layers=1)
    ticks_rec = estimate_stage3_architecture_ticks_32k_per_token(num_layers=6, attention_layers=0)
    assert ticks_hybrid > 0 and ticks_rec > 0

    candidates = [
        {
            "arm_name": "pure_attention",
            "bot_token_loss": 2.00,
            "name_recall_rate": 0.80,
            "estimated_ticks_32k_per_token": 70000.0,
        },
        {
            "arm_name": "hybrid",
            "bot_token_loss": 2.02,  # within 2% of 2.00
            "name_recall_rate": 0.75,  # within 10 percentage points of 0.80
            "estimated_ticks_32k_per_token": 60000.0,  # fewer ticks -> wins
        },
        {
            "arm_name": "pure_recurrent",
            "bot_token_loss": 1.98,
            "name_recall_rate": 0.50,  # > 10 points below 0.80 -> disqualified
            "estimated_ticks_32k_per_token": 55000.0,
        },
    ]
    winner = select_e031_winner(candidates)
    assert winner["arm_name"] == "hybrid"


def test_e032_addon_keep_rule_and_stage3_final_config() -> None:
    base = {"bot_token_loss": 2.00, "estimated_ticks_32k_per_token": 100000.0}
    better_loss = {"bot_token_loss": 1.97, "estimated_ticks_32k_per_token": 100000.0}
    tiny_gain = {"bot_token_loss": 1.99, "estimated_ticks_32k_per_token": 100000.0}
    faster = {"bot_token_loss": 2.005, "estimated_ticks_32k_per_token": 95000.0}
    assert should_keep_addon(base, better_loss) is True
    assert should_keep_addon(base, tiny_gain) is False
    assert should_keep_addon(base, faster) is True
    assert FINAL_CONFIG_PATH.is_file()
