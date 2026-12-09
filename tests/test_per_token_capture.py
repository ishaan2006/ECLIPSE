from pathlib import Path

import sentencepiece as spm

from tools.ffn_observatory.research.per_token_capture import (
    PerTokenCapture,
    analyze_x31_digit_code_overlap,
    analyze_x32_neighborhood_depth,
    analyze_x33_distinct_codes_entropy,
    analyze_x34_position_dependence,
    analyze_x35_prompt_reply_match,
    analyze_x36_route_signatures,
    analyze_x37_router_margin,
    analyze_x38_clamp_loss,
    analyze_x39_near_miss_gap,
    analyze_x40_settle_depth,
    analyze_x41_attn_vs_ffn_margin,
    analyze_x42_pointer_hit_ffn_codes,
    analyze_x43_linear_probe,
    analyze_x45_grad_times_act,
    analyze_x47_failure_taxonomy,
    analyze_x48_checkpoint_comparison,
)
from tools.ffn_observatory.research.selection_baseline import REPOSITORY_ROOT, _load_student
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH


def test_per_token_capture_smoke():
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    model = _load_student(REPOSITORY_ROOT / "build/S3-T19b/student_best.pt", "cpu")

    prompt_ids = processor.encode("<ste><user>15 plus 27<bot>", out_type=int)
    reply_ids = processor.encode("<calc>15+27</calc>42 . <end>", out_type=int)

    with PerTokenCapture(model, device="cpu") as capture:
        row = capture.capture_sequence(
            row_index=0,
            prompt_ids=prompt_ids,
            generated_ids=reply_ids,
            processor=processor,
            prompt_text="15 plus 27",
            gold_reply="<calc>15+27</calc>42 .",
            is_correct=True,
        )

    assert row.row_index == 0
    assert len(row.tokens) > 0
    first_tok = row.tokens[0]
    assert len(first_tok.expert) == 6
    assert len(first_tok.router_logits) == 6
    assert len(first_tok.router_margin) == 6
    assert len(first_tok.winner_indices) == 6
    assert len(first_tok.winner_codes) == 6

    # Test all analysis routines
    rows = [row]
    res31 = analyze_x31_digit_code_overlap(rows)
    assert "layer_0_digit_code_jaccard" in res31

    res32 = analyze_x32_neighborhood_depth(rows)
    assert "layer_0_mean_adjacent_sim" in res32

    res33 = analyze_x33_distinct_codes_entropy(rows)
    assert "layer_0_unique_code_patterns" in res33

    res34 = analyze_x34_position_dependence(rows)
    assert "mean_position_code_l2_diff" in res34

    res35 = analyze_x35_prompt_reply_match(rows)
    assert "mean_prompt_reply_digit_jaccard" in res35

    res36 = analyze_x36_route_signatures(rows)
    assert "unique_passing_signatures" in res36

    res37 = analyze_x37_router_margin(rows)
    assert "mean_router_margin_correct" in res37

    res38 = analyze_x38_clamp_loss(rows)
    assert "mean_overshoot_correct" in res38

    res39 = analyze_x39_near_miss_gap(rows)
    assert "mean_near_miss_gap_correct" in res39

    res40 = analyze_x40_settle_depth(rows, model)
    assert "mean_settle_depth" in res40

    res41 = analyze_x41_attn_vs_ffn_margin(rows)
    assert "mean_router_margin" in res41

    res42 = analyze_x42_pointer_hit_ffn_codes(rows)
    assert "pointer_hit_rate_on_digits" in res42

    res43 = analyze_x43_linear_probe(rows)
    assert "layer_0_digit_probe_acc" in res43

    res45 = analyze_x45_grad_times_act(model, processor)
    assert "grad_x_act_correlation_with_ablation" in res45

    res47 = analyze_x47_failure_taxonomy({}, rows)
    assert "total_failures" in res47

    res48 = analyze_x48_checkpoint_comparison(Path("build"))
    assert "checkpoints_available" in res48
