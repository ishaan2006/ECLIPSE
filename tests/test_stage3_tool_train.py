"""[host-int] Training generator: no leakage into the locked test set, held-out wording unused, tool rows verified."""
import json
from pathlib import Path

import pytest

from tools import build_stage3_tool_train as train

pytest.importorskip("sentencepiece")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built():
    prompts = train.read_lines(train.LOCKED_DIRECTORY / "locked_prompt_hashes.txt")
    calls = train.read_lines(train.LOCKED_DIRECTORY / "locked_call_hashes.txt")
    rows, info = train.build_generated(prompts, calls)
    return rows, prompts, calls, info


def test_no_locked_prompt_or_call(built):
    rows, prompts, calls, _ = built
    assert rows
    for row in rows:
        assert not set(train.row_prompt_hashes(row)) & prompts
        assert not set(train.row_call_hashes(row)) & calls


def test_no_held_out_templates(built):
    rows, *_ = built
    reserved = {item["template_id"] for item in json.loads((train.LOCKED_DIRECTORY / "reserved_templates.json").read_text())}
    assert not {row["template_id"] for row in rows} & reserved


def test_tool_rows_fit_budgets_and_are_deterministic(built):
    rows, prompts, calls, _ = built
    for row in rows:
        tokens = row["gold"]["tokens"]
        assert tokens["generated_reply"] <= 45 and tokens["context_total"] <= 120
    again = train.build_generated(prompts, calls)[0]
    assert [r["id"] for r in again[:50]] == [r["id"] for r in rows[:50]]


def test_replay_filter_drops_stale_rows():
    stale = {"category": "arithmetic", "turns": [{"role": "user", "text": "what is 623 divided by 65"},
                                                {"role": "bot", "text": "<calc>623/65</calc>9."}]}
    unit = {"category": "unit conversion", "turns": [{"role": "user", "text": "convert 63 centimeters to millimeters"},
                                                     {"role": "bot", "text": "<calc>63*10</calc>630 millimeters."}]}
    fine = {"category": "arithmetic", "turns": [{"role": "user", "text": "what is 516 times 929"},
                                               {"role": "bot", "text": "<calc>516*929</calc>479364."}]}
    assert train.replay_row_problem(stale) == "result_differs_from_current_tools"
    assert train.replay_row_problem(unit) == "category_replaced_by_new_tools"
    assert train.replay_row_problem(fine) is None


def test_generated_rows_use_the_new_formats(built):
    rows, *_ = built
    from reference.stage3_tools import canonical_call
    texts = [r["turns"][-1]["text"] for r in rows]
    assert any("<calc>ans" in t or "conv ans" in t for t in texts)
    assert any("<calc>conv " in t for t in texts) and any("<calc>at " in t for t in texts) and any("<calc>int " in t for t in texts)
    assert any("ERR zero" in t or "no trig" in t for t in texts)
    for row in rows:
        for call in row["gold"].get("calls", []):
            assert canonical_call(call["code"]) == call["code"]
            assert not call["code"].startswith(("factor", "integrate", "convert", "eval "))
