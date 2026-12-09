from tools.ffn_observatory.research.forgetting import build_forgetting_report


def test_o36_reports_category_accuracy_and_forgetting_transitions() -> None:
    report = build_forgetting_report({"r1": "math", "r2": "story"}, {1: {"r1": True, "r2": False}, 2: {"r1": False, "r2": True}})
    interval = report["intervals"][0]
    assert interval["forgotten"] == interval["gained"] == 1
    assert interval["by_category"]["math"]["forgotten"] == 1
    assert report["checkpoints"][1]["accuracy_by_category"]["math"] == 0.0
