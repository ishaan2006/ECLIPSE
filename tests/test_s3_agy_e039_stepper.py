"""F57 allowed-set stepper and F58 fallback browser hand-checked acceptance."""

from tools.ffn_observatory.research.allowed_set_stepper import inspect_step, worked_example_traces
from tools.ffn_observatory.research.fallback_browser import browse_fallbacks


def test_plan_example_351_plus_905_steps_from_90_to_only_5() -> None:
    trace = worked_example_traces()["351 plus 905"]
    after_90 = trace[6]
    assert after_90["current_numeric_prefix"] == "90"
    assert after_90["allowed_tokens"] == [{"id": 5, "text": "5"}]
    assert after_90["chosen_token"] == {"id": 5, "text": "5"}
    assert after_90["outcome"] == "constrained"
    assert trace[-1]["chosen_token"]["text"] == "</calc>"
    assert trace[-1]["outcome"] == "constrained"


def test_plan_example_66_apples_blocks_extra_6_and_allows_plus() -> None:
    trace = worked_example_traces()["66 apples"]
    after_66 = trace[2]
    assert after_66["current_numeric_prefix"] == "66"
    assert after_66["allowed_tokens"] == [{"id": 10, "text": "+"}, {"id": 11, "text": "</calc>"}]
    assert after_66["raw_top_choice"] == {"id": 6, "text": "6"}
    assert after_66["chosen_token"] == {"id": 10, "text": "+"}
    assert after_66["outcome"] == "constrained"


def test_stepper_exposes_prompt_constants_parser_state_and_masked_scores() -> None:
    pieces = {0: "5", 1: "9", 2: "+"}
    step = inspect_step(prompt="351 and 905", constants=("10",), state=("90",), pieces=pieces,
                        raw_scores=(1.0, 4.0, 3.0), position=8, row_id="synthetic-1", decode_mode="shipped")
    assert step["S"] == ["351", "905"]
    assert step["C"] == ["10"]
    assert step["prompt_numbers_S"] == ["351", "905"]
    assert step["constants_C"] == ["10"]
    assert step["parser_state"] == "in_number"
    assert step["current_numeric_prefix"] == "90"
    assert step["allowed_token_ids"] == [0]
    assert step["raw_top_choice"]["id"] == 1
    assert step["chosen_token"]["id"] == 0
    assert step["masked_scores"] == [1.0, None, None]
    assert step["row_id"] == "synthetic-1" and step["decode_mode"] == "shipped"

    # Explicit parser state passed in
    step_explicit = inspect_step(prompt="351 and 905", constants=("10",), state=("",), pieces=pieces,
                                 raw_scores=(1.0, 4.0, 3.0), parser_state="after_operator")
    assert step_explicit["parser_state"] == "after_operator"


def test_empty_allowed_set_is_recorded_as_an_inspectable_fallback() -> None:
    step = inspect_step(prompt="", constants=(), state=("",), pieces={0: "7"}, raw_scores=(2.0,),
                        row_id="synthetic-fallback", decode_mode="shipped")
    assert step["outcome"] == "fallback_unconstrained"
    assert step["fallback_reason"] == "no allowed token for the current state"
    assert step["allowed_token_ids"] == []
    summary = browse_fallbacks([{
        "row_id": step["row_id"], "decode_mode": step["decode_mode"], "decision_steps": 1,
        "fallbacks": [{"reason": step["fallback_reason"], "state": step["current_numeric_prefix"],
                       "allowed_candidates": step["allowed_token_ids"], "chosen": step["chosen_token"]["id"],
                       "position": step["position"]}],
    }])
    assert summary["fallbacks"] == [{"row_id": "synthetic-fallback", "decode_mode": "shipped", "fallback_index": 0,
                                      "reason": "no allowed token for the current state", "state": "",
                                      "allowed_set": [], "chosen_token": 0, "position": None}]


def test_fallback_browser_strictly_alarms_above_five_percent() -> None:
    five = browse_fallbacks([{"row_id": "r", "decode_mode": "shipped", "decision_steps": 100,
                              "fallbacks": [{"reason": "no allowed token"}] * 5}])
    six = browse_fallbacks([{"row_id": "r", "decode_mode": "shipped", "decision_steps": 100,
                             "fallbacks": [{"reason": "no allowed token"}] * 6}])
    assert five["fallback_rate"] == 0.05
    assert five["alarm_above_5_percent"] is False
    assert six["fallback_rate"] == 0.06
    assert six["alarm_above_5_percent"] is True
    assert six["affected_rows"] == 1 and six["affected_row_rate"] == 1.0


def test_fallback_browser_zero_opportunities_are_unknown_and_outside_steps_excluded() -> None:
    no_steps = browse_fallbacks([{"row_id": "r0", "decode_mode": "shipped", "decision_steps": 0, "fallbacks": []}])
    assert no_steps["fallback_rate"] is None
    assert no_steps["alarm_above_5_percent"] is None
    assert no_steps["small_sample"] is True

    mixed = browse_fallbacks([
        {"row_id": "r1", "decode_mode": "shipped", "decision_steps": 10, "fallbacks": []},
        {"row_id": "r2", "decode_mode": "no-injection", "decision_steps": 10,
         "fallbacks": [{"reason": "forced", "position": 2, "state": "", "allowed_candidates": [], "chosen": 7}]},
    ])
    assert mixed["decision_opportunities"] == 20  # supplied counts are inside-calc only
    assert mixed["fallback_rate"] == 0.05
    assert set(mixed["by_decode_mode"]) == {"shipped", "no-injection"}
