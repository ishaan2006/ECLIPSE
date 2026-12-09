from tools.ffn_observatory.research.loss_mask_view import check_loss_mask, view_loss_mask


def test_o32_masks_injected_calc_result_and_detects_929_repeat() -> None:
    tokens = [10, 929, 11, 2]
    mask = [1.0, 0.0, 0.0, 0.0]
    spans = [(1, 3)]
    rows = view_loss_mask(tokens, mask, injected_result_spans=spans)
    assert [row["role"] for row in rows] == ["trainable_bot", "injected_result", "injected_result", "padding"]
    assert [violation["kind"] for violation in check_loss_mask(tokens, mask, injected_result_spans=spans)] == [
        "leading_space_token_in_injected_result"
    ]
