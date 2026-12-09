from tools.ffn_observatory.research.tokenization_parity import compare_token_sequences


def test_o33_aligns_inserted_929_without_shifting_later_tokens() -> None:
    diffs = compare_token_sequences([1, 929, 2, 3], [1, 2, 3])
    assert diffs == [{"index": 1, "status": "only_training", "training_index": 1, "runtime_index": None, "training_token_id": 929, "runtime_token_id": None}]
