"""Host-only tests for Stage 3 calculator math and chat data validation."""

import json
from pathlib import Path

import pytest

from reference.stage3_calc_evaluator import (
    CalcRangeError,
    CalcSyntaxError,
    evaluate_expression,
    evaluate_expression_or_error,
)
from train.stage3_chat_filters import (
    ConversationParseError,
    filter_conversations,
    parse_generation_output,
    serialize_chatml,
)
from train.stage3_chat_generation import (
    SCHEMA_PATH,
    _build_generation_prompt,
    _extract_calc_expressions,
    dry_run_message,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPOSITORY_ROOT / "golden/stage3_calc/golden_vectors.jsonl"


def make_record(user_text="what is 2 plus 3", bot_text="<calc>2 + 3</calc>5", *, style="ste"):
    return {
        "style": style,
        "category": "arithmetic",
        "turns": [
            {"role": "user", "text": user_text},
            {"role": "bot", "text": bot_text},
        ],
    }


def test_calc_golden_vectors_all_match():
    rows = [json.loads(line) for line in GOLDEN_PATH.read_text().splitlines()]
    assert len(rows) >= 300
    assert sum(row["expected"] == "ERR" for row in rows) >= 4
    for row in rows:
        assert evaluate_expression_or_error(row["expression"]) == row["expected"]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("-7 / 3", -2),
        ("7 / -3", -2),
        ("-7 % 3", -1),
        ("7 % -3", 1),
        ("-(3 + 4) * 2", -14),
        ("-8388608", -(1 << 23)),
        ("8388607", (1 << 23) - 1),
    ],
)
def test_calc_hand_computed_cases(expression, expected):
    assert evaluate_expression(expression) == expected


@pytest.mark.parametrize("expression", ["8388608", "-8388609", "1000000 * 10", "1 / 0", "3 +", "1 ** 2", "1.5"])
def test_calc_rejects_range_and_syntax_errors(expression):
    with pytest.raises((CalcRangeError, CalcSyntaxError)):
        evaluate_expression(expression)


def test_generation_parser_accepts_json_array_and_fence():
    encoded = json.dumps([make_record()])
    assert parse_generation_output(encoded) == [make_record()]
    assert parse_generation_output(f"```json\n{encoded}\n```") == [make_record()]


def test_generation_parser_accepts_codex_object_wrapped_schema_output():
    wrapped = json.dumps({"conversations": [make_record()]})
    assert parse_generation_output(wrapped) == [make_record()]


def test_generation_parser_removes_null_style_after_from_strict_schema_turns():
    record = make_record()
    for turn in record["turns"]:
        turn["style_after"] = None
    parsed = parse_generation_output(json.dumps({"conversations": [record]}))
    assert parsed == [make_record()]


def test_codex_output_schema_uses_object_wrapper_and_prompts_match():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["type"] == "object"
    assert schema["required"] == ["conversations"]
    turn_schema = schema["properties"]["conversations"]["items"]["properties"]["turns"]["items"]
    assert set(turn_schema["required"]) == set(turn_schema["properties"])
    assert None in turn_schema["properties"]["style_after"]["enum"]
    assert 'JSON object with one `conversations` array' in _build_generation_prompt(
        count=1, kind="gold"
    )
    assert 'JSON object with one `conversations` array' in _build_generation_prompt(
        count=1, kind="gold", rewrite_records=[make_record()]
    )


@pytest.mark.parametrize("output", ["not json", "{}", "null"])
def test_generation_parser_rejects_malformed_output(output):
    with pytest.raises(ConversationParseError):
        parse_generation_output(output)


def test_generation_parser_rejects_invalid_object_wrapper():
    with pytest.raises(ConversationParseError):
        parse_generation_output('{"conversations": [], "extra": true}')


def test_generation_parser_array_with_bad_record_is_filtered_as_malformed():
    records = parse_generation_output('[1]')
    kept, stats = filter_conversations(records)
    assert kept == []
    assert stats == {"malformed": 1}


def test_filter_dry_run_three_test_only_records():
    records = [
        make_record("what is 2 plus 3?", "<calc>2 + 3</calc>5"),
        make_record("how much is 9 times 4?", "<calc>9 * 4</calc>36"),
        {
            "style": "normal",
            "category": "memory",
            "turns": [
                {"role": "user", "text": "remember my name is Kai"},
                {"role": "bot", "text": "I will remember Kai in this conversation."},
                {"role": "user", "text": "what is my name?"},
                {"role": "bot", "text": "Your name is Kai."},
            ],
        },
    ]
    kept, stats = filter_conversations(records)
    assert len(kept) == 3
    assert stats == {}
    assert all(isinstance(serialize_chatml(record), str) for record in kept)
    dry_kept, dry_stats, chatml = dry_run_message(json.dumps(records))
    assert dry_kept == kept
    assert dry_stats == {}
    assert len(chatml) == 3


def test_filter_normalizes_ascii_and_verifies_calc_result():
    records = [
        make_record("what’s 2 + 3?", "Use “2 + 3.” <calc>2 + 3</calc>5"),
        make_record("bad answer", "<calc>2 + 3</calc>6"),
        make_record("missing result", "<calc>2 + 3</calc>"),
        make_record("bad tag", "<calc>2 + 3"),
        make_record("foreign", "café"),
    ]
    kept, stats = filter_conversations(records)
    assert len(kept) == 1
    assert kept[0]["turns"][0]["text"] == "what's 2 + 3?"
    assert kept[0]["turns"][1]["text"].startswith('Use "2 + 3."')
    assert stats == {"calc_mismatch": 3, "non_ascii": 1}


def test_filter_removes_oversize_product_claims_and_duplicates():
    records = [
        make_record("hello", "A " * 33),
        make_record("hello", "I am ChatGPT."),
        make_record("hello there", "The answer is yes."),
        make_record("hello there!", "The answer is yes!"),
    ]
    kept, stats = filter_conversations(records)
    assert len(kept) == 1
    assert stats == {"reply_too_long": 1, "product_mention": 1, "duplicate": 1}


def test_filter_rejects_invalid_role_order():
    record = make_record()
    record["turns"].reverse()
    kept, stats = filter_conversations([record])
    assert kept == []
    assert stats == {"malformed": 1}


def test_filter_rejects_control_characters_and_style_after_on_bot():
    control = make_record("hello\tthere", "A short reply.")
    wrong_style_control = make_record("talk normally", "A short reply.")
    wrong_style_control["turns"][1]["style_after"] = "normal"
    kept, stats = filter_conversations([control, wrong_style_control])
    assert kept == []
    assert stats == {"non_ascii": 1, "malformed": 1}


def test_chatml_emits_style_switch_before_next_bot_turn():
    conversation = {
        "style": "ste",
        "category": "style",
        "turns": [
            {"role": "user", "text": "talk normally", "style_after": "normal"},
            {"role": "bot", "text": "I will use normal English."},
        ],
    }
    assert serialize_chatml(conversation) == (
        "<ste><user>talk normally<normal><bot>I will use normal English.<end>"
    )


def test_rewrite_prompt_preserves_calc_expression_contract():
    records = [make_record()]
    prompt = _build_generation_prompt(count=1, kind="bulk", rewrite_records=records)
    assert "Keep every fact" in prompt
    assert "<calc>" in prompt
    assert _extract_calc_expressions(records) == [["2 + 3"]]
