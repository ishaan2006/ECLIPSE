from tools.ffn_observatory.research.token_curves import build_token_learning_curves


def test_o35_fixed_probe_rows_keep_missing_checkpoint_gaps() -> None:
    report = build_token_learning_curves(["r1", "r2"], {0: {"r1": True, "r2": False}, 1: None, 2: {"r1": False}})
    assert report["rows"] == {"r1": [True, None, False], "r2": [False, None, None]}
    assert report["checkpoints"][1]["accuracy"] is None
