"""Hand-calculated R62 constrained-step work and estimate fixtures [host]."""

from tools.ffn_observatory.research.constrained_step_cost import (
    ConstrainedStepWork,
    WorkRates,
    count_work,
    estimate_constrained_cost,
)
from tools.ffn_observatory.research.kernel_cycles import LayerKernelSelection


def _step(step_id, class_rows, token_rows, grammar, fallback=0):
    return ConstrainedStepWork(step_id, frozenset(class_rows), frozenset(token_rows), grammar, fallback)


def test_counts_unique_head_rows_per_step_and_explicit_fallback_work():
    # Reused class candidate 7 is counted once within step A; the next step is a new evaluation.
    actual = count_work([
        _step("A", [2, 7, 7], [10, 11, 12], grammar=4),
        _step("B", [7], [], grammar=1, fallback=3),
    ])
    assert actual == {
        "step_count": 2,
        "unique_class_head_rows": 3,
        "unique_token_head_rows": 3,
        "grammar_operations": 5,
        "fallback_work": 3,
        "per_step": [
            {"step_id": "A", "unique_class_head_rows": 2, "unique_token_head_rows": 3,
             "grammar_operations": 4, "fallback_work": 0},
            {"step_id": "B", "unique_class_head_rows": 1, "unique_token_head_rows": 0,
             "grammar_operations": 1, "fallback_work": 3},
        ],
    }


def test_estimated_saving_uses_explicit_baseline_and_rate_model():
    actual = [_step("one", [1, 3], [10, 11], grammar=2)]
    baseline = [_step("one", [1, 2, 3, 4], [10, 11, 12, 13], grammar=5)]
    result = estimate_constrained_cost(
        actual,
        baseline,
        rates=WorkRates(10, 2, 3, 7),
        class_kernel=LayerKernelSelection("class", "plain_c_dense_int8", 4, 2),
        token_kernel=LayerKernelSelection("token", "plain_c_dense_int8", 4, 4),
    )
    assert result["constrained_estimated_cycles"] == 30  # 2*10 + 2*2 + 2*3
    assert result["baseline_estimated_cycles"] == 63  # 4*10 + 4*2 + 5*3
    assert result["estimated_cycle_saving"] == 33
    assert result["work_saving"] == {
        "class_head_rows": 2, "token_head_rows": 2, "grammar_operations": 3, "fallback_work": 0
    }
    assert result["result_label"] == "[ESTIMATE]"


def test_unknown_kernel_propagates_unknown_even_when_work_is_zero():
    result = estimate_constrained_cost(
        [_step("constrained", [], [], grammar=0)],
        [_step("baseline", [], [], grammar=0)],
        rates=WorkRates(0, 0, 0, 0),
        class_kernel=LayerKernelSelection("class", "missing_kernel", 2, 2),
        token_kernel=LayerKernelSelection("token", "plain_c_dense_int8", 2, 2),
    )
    assert result["constrained_work"]["unique_class_head_rows"] == 0
    assert result["constrained_estimated_cycles"] is None
    assert result["baseline_estimated_cycles"] is None
    assert result["estimated_cycle_saving"] is None
    assert "no cycle model" in result["unknown_reason"]


def test_rejects_negative_ids_counts_and_duplicate_steps():
    try:
        _step("bad", [-1], [], 0)
    except ValueError as error:
        assert "row IDs" in str(error)
    else:
        raise AssertionError("negative row id accepted")

    try:
        count_work([_step("same", [], [], 0), _step("same", [], [], 0)])
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("duplicate step accepted")

    try:
        _step("bad", [], [], -1)
    except ValueError as error:
        assert "non-negative" in str(error)
    else:
        raise AssertionError("negative grammar count accepted")
