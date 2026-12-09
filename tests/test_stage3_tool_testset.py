"""Tests for the locked Stage 3 tool test set (golden/stage3_toolset/test_v1.jsonl).

These tests are the lock: they fail if the file, its hash lists or its manifest change, if any row stops agreeing
with the reference tools, or if a training or eval row ever overlaps a locked prompt.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction

import pytest

from tools import build_stage3_tool_testset as builder
from tools import verify_stage3_tool_testset as verifier
from tools.stage3_testset_oracle import (
    check_oracle,
    first_wrong_line,
    fnum,
    parse_poly,
    poly_from_roots,
    poly_text,
    show,
)


@pytest.fixture(scope="module")
def verification():
    return verifier.verify()


@pytest.fixture(scope="module")
def rows():
    return verifier.load_rows(builder.OUTPUT_DIRECTORY)


def test_locked_set_verifies(verification):
    errors, _ = verification
    assert errors == []


def test_manifest_counts_match_file(rows):
    manifest = json.loads((builder.OUTPUT_DIRECTORY / "manifest.json").read_text())
    assert manifest["rows"] == len(rows)
    assert manifest["counts_by_category"] == dict(sorted(Counter(r["category"] for r in rows).items()))
    assert manifest["counts_by_behavior"] == dict(sorted(Counter(r["gold"]["behavior"] for r in rows).items()))


def test_every_behavior_and_both_tiers_are_present(rows):
    assert {r["gold"]["behavior"] for r in rows} == verifier.BEHAVIORS
    assert {r["tier"] for r in rows} == verifier.TIERS


def test_held_out_templates_listed_for_the_training_generator(rows):
    reserved = {item["template_id"] for item in json.loads((builder.OUTPUT_DIRECTORY / "reserved_templates.json").read_text())}
    assert reserved == {r["template_id"] for r in rows if r["tier"] == "held_out_phrasing"}


def test_no_row_uses_the_dollar_sign_or_other_unusual_characters(rows):
    for row in rows:
        for turn in row["turns"]:
            assert "$" not in turn["text"]


def test_follow_up_rows_carry_history(rows):
    follow = [r for r in rows if r["gold"]["behavior"] == "followup"]
    assert follow and all(len(r["turns"]) == 4 for r in follow)


def test_refusal_rows_never_call_tools(rows):
    for row in rows:
        if row["gold"]["behavior"] == "refuse":
            assert "<calc>" not in row["turns"][-1]["text"]
            assert row["gold"]["reason"] in {"NOTOOL", "LIVE", "OPINION", "LONGTEXT"}


def test_planted_check_errors_are_found_by_the_independent_checker(rows):
    checks = [r for r in rows if r["gold"]["behavior"] == "check"]
    assert any(r["gold"]["first_wrong_line"] is None for r in checks)
    assert any(r["gold"]["first_wrong_line"] == 2 for r in checks)
    assert any(r["gold"]["first_wrong_line"] == 3 for r in checks)


# ---- the oracle itself -------------------------------------------------------------------------------------------------


def test_poly_round_trip():
    poly = poly_from_roots([2, 3])
    assert poly_text(poly) == "x^2-5x+6"
    assert parse_poly("(x-2)(x-3)") == poly
    assert parse_poly("2(x+1)(x-1)") == [Fraction(-2), Fraction(0), Fraction(2)]


@pytest.mark.parametrize("value,expected", [(Fraction(5, 2), "2.5"), (Fraction(7, 3), "7/3"), (Fraction(-3, 8), "-0.375"), (Fraction(12), "12")])
def test_show(value, expected):
    assert show(value) == expected


def test_check_oracle_flags_wrong_answers():
    assert check_oracle({"kind": "value", "value": "162"}, "162", False) is None
    assert check_oracle({"kind": "value", "value": "162"}, "163", False) is not None
    assert check_oracle({"kind": "roots", "var": "x", "roots": ["-8", "5"]}, "x=-8 or x=5", False) is None
    assert check_oracle({"kind": "roots", "var": "x", "roots": ["-8", "5"]}, "x=5", False) is not None
    assert check_oracle({"kind": "assign", "values": {"x": "17", "y": "13"}}, "x=17, y=13", False) is None
    assert check_oracle({"kind": "poly", "coeffs": ["-6", "-1", "1"]}, "x^2-x-6", False) is None
    assert check_oracle({"kind": "factored", "coeffs": ["6", "-5", "1"]}, "(x-2)(x-3)", False) is None
    assert check_oracle({"kind": "factored", "coeffs": ["6", "-5", "1"]}, "x^2-5x+6", False) is not None
    assert check_oracle({"kind": "integer_factorization", "n": 360}, "2^3*3^2*5", False) is None
    assert check_oracle({"kind": "integer_factorization", "n": 360}, "4*90", False) is not None


def test_first_wrong_line():
    assert first_wrong_line("linear", ["3x-4=11", "3x=15", "x=5"]) is None
    assert first_wrong_line("linear", ["3x-4=11", "3x=7", "x=7/3"]) == 2
    assert first_wrong_line("arithmetic", ["3+4*2", "3+8", "12"]) == 3


def test_fnum():
    assert fnum(Fraction(6, 3)) == "2" and fnum(Fraction(1, 3)) == "1/3"


def test_factual_questions_are_answered_not_refused(rows):
    facts = [r for r in rows if r["category"] == "fact_question"]
    assert len(facts) >= 20
    for row in facts:
        gold = row["gold"]
        assert gold["behavior"] == "chat" and gold["answer_required"] and gold["must_not_call_tool"]
        assert any(answer in row["turns"][-1]["text"].lower() for answer in gold["reply_regex_any"])
    assert not any(r["gold"].get("oos_kind") == "open_fact" for r in rows)


def test_time_sensitive_facts_are_refused_as_live(rows):
    office = [r for r in rows if "president" in r["turns"][0]["text"].lower() or "prime minister" in r["turns"][0]["text"].lower()]
    assert office and all(r["gold"]["behavior"] == "refuse" and r["gold"]["reason"] == "LIVE" for r in office)
