"""F102 acceptance tests: word-level overlap and two-consecutive warning."""

from tools.ffn_observatory.research.jaccard_stuck_detector import analyze_hypotheses, jaccard, tokenize_hypothesis


def test_identical_documents_have_unit_jaccard_and_different_documents_do_not() -> None:
    assert (
        jaccard(
            tokenize_hypothesis("[mine] Copy digits from prompts."),
            tokenize_hypothesis("[MINE] Copy digits from prompts."),
        )
        == 1.0
    )
    assert jaccard(tokenize_hypothesis("copy digits"), tokenize_hypothesis("optimizer schedule")) == 0.0


def test_empty_hypotheses_are_handled() -> None:
    result = analyze_hypotheses([("E1", ""), ("E2", "")])
    assert result["rows"][1]["comparisons"][0]["jaccard"] == 1.0
    assert not result["force_different_strategy_arm"]


def test_warning_requires_two_consecutive_experiments_and_only_advises() -> None:
    docs = [(f"E{i}", "same hypothesis words") for i in range(4)]
    result = analyze_hypotheses(docs)
    assert result["force_different_strategy_arm"] is True
    assert "two consecutive" in result["warning"]


def test_one_high_overlap_does_not_flag_strategy_arm() -> None:
    docs = [("E1", "alpha beta"), ("E2", "alpha beta"), ("E3", "gamma delta")]
    result = analyze_hypotheses(docs)
    assert result["force_different_strategy_arm"] is False
