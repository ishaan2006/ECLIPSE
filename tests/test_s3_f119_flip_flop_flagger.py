from tools.ffn_observatory.research.flip_flop import flag_flip_flop_rows


def test_f119_flags_seed_flips_but_ignores_missing_runs() -> None:
    report = flag_flip_flop_rows({"a": {"sel000": True, "sel001": True}, "b": {"sel000": False, "sel001": None}, "c": {"sel000": True}})
    assert report["flagged_row_ids"] == ["sel000"]
    assert "sel001" not in report["flagged_row_ids"]
    assert report["sensitivity_only"] is True
