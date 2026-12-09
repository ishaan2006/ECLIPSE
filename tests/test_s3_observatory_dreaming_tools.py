"""E042 dreaming tool set: acceptance tests (written before the implementation).

Covers four modules in tools/ffn_observatory/research/:
  O8  coverage.py       training-coverage lookup (training files only; "coverage unknown" when a file is missing)
  F83 neighborhood.py   verified neighborhood variants with lineage (answers recomputed by the calc evaluator)
  F84 round_ledger.py   append-only dream-round ledger with the replay quota (>= 70% by row occurrence)
  F86 stop_advisor.py   advisory stop flags: a round with no bucket gain under a declared noise rule, and 3 rounds

All numbers are [host]. These tests use synthetic rows written to pytest's tmp_path. They never open evaluation
files and never open experiment records.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reference.stage3_calc_evaluator import evaluate_expression
from tools.ffn_observatory.research.coverage import (
    COVERAGE_UNKNOWN,
    build_prompt_coverage_keys,
    training_coverage_for_prompt,
)
from tools.ffn_observatory.research.neighborhood import (
    TRANSFORMATION_DIGIT_CHANGE,
    TRANSFORMATION_DIGIT_LENGTH_MINUS_ONE,
    TRANSFORMATION_DIGIT_LENGTH_PLUS_ONE,
    TRANSFORMATION_PHRASING_CHANGE,
    TRANSFORMATION_SWAP_COMMUTATIVE_OPERANDS,
    FailingRow,
    generate_verified_neighborhood,
    to_training_row,
)
from tools.ffn_observatory.research.round_ledger import (
    ReplayQuotaViolation,
    RoundGateViolation,
    append_dream_round,
    read_dream_rounds,
)
from tools.ffn_observatory.research.stop_advisor import (
    MAXIMUM_ACCEPTED_ROUNDS,
    NoiseRule,
    advise_on_dream_rounds,
)


def _training_row(user_text: str, calc_expression: str, answer_suffix: str = "") -> str:
    row = {
        "style": "ste",
        "category": "word problem",
        "turns": [
            {"role": "user", "text": user_text},
            {"role": "bot", "text": f"<calc>{calc_expression}</calc>{answer_suffix}"},
        ],
    }
    return json.dumps(row)


# ---------------------------------------------------------------------------------------------------------------------
# O8 training-coverage lookup
# ---------------------------------------------------------------------------------------------------------------------


def test_template_key_ignores_digit_values_case_and_spacing() -> None:
    first = build_prompt_coverage_keys("60 cookies  shared equally by 12 kids. how many each", "60/12")
    second = build_prompt_coverage_keys("7 Cookies shared equally by 3 kids. HOW MANY each", "7/3")
    assert first.template == second.template == "# cookies shared equally by # kids. how many each"


def test_operator_key_and_digit_lengths_come_from_the_gold_expression() -> None:
    division = build_prompt_coverage_keys("x", "60/12")
    addition = build_prompt_coverage_keys("x", "60+12")
    longer = build_prompt_coverage_keys("x", "600/12")
    assert division.operator == "/"
    assert addition.operator == "+"
    assert division.digit_lengths == (2, 2)
    assert longer.digit_lengths == (3, 2)


def test_unary_minus_is_not_counted_as_an_operator() -> None:
    keys = build_prompt_coverage_keys("x", "-5*(-3)")
    assert keys.operator == "*"


def test_coverage_counts_three_nested_levels(tmp_path: Path) -> None:
    chat_file = tmp_path / "chat_train.jsonl"
    arith_file = tmp_path / "arith_train.jsonl"
    chat_file.write_text(
        "\n".join(
            [
                _training_row("60 cookies shared equally by 12 kids. how many each", "60/12", "5 cookies each."),
                _training_row("8 cookies shared equally by 4 kids. how many each", "8/4", "2 each."),
                _training_row("60 cookies shared equally by 12 kids. how many each", "60+12"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    arith_file.write_text(
        _training_row("9 cookies shared equally by 3 kids. how many each", "9/3") + "\n" + "\n",
        encoding="utf-8",
    )

    report = training_coverage_for_prompt(
        "7 cookies shared equally by 3 kids. how many each",
        "7/3",
        training_file_paths=(chat_file, arith_file),
    )

    assert report.status == "known"
    assert report.template_rows == 4  # every cookie-sharing row, any operator or digit length
    assert report.template_and_operator_rows == 3  # the "/" rows
    assert report.template_operator_digit_lengths_rows == 2  # "8/4" and "9/3" have (1,1); "60/12" has (2,2)
    assert report.missing_training_files == ()
    assert report.exact_rows == 0
    assert report.template_operator_operand_order_rows == 0  # operands 7/3 differ from every training expression
    assert report.prompt_fingerprint_rows == 0
    assert len(report.dataset_sha256) == 2
    assert report.normalization_version.startswith("coverage-v2-")


def test_exact_and_category_coverage_distinguish_ordered_expressions(tmp_path: Path) -> None:
    training = tmp_path / "training.jsonl"
    training.write_text(
        "\n".join(
            [
                _training_row("8 red and 3 blue", "8-3"),
                _training_row("8 red and 3 blue", "3-8"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = training_coverage_for_prompt(
        "8 RED and 3 blue", "8-3", (training,), prompt_category="word problem"
    )
    assert report.exact_rows == 1
    assert report.template_operator_operand_order_rows == 1
    assert report.category_rows == 2
    assert report.prompt_fingerprint_rows == 2
    assert report.expression_fingerprint_rows == 1


def test_digit_lengths_must_match_for_the_full_key(tmp_path: Path) -> None:
    chat_file = tmp_path / "chat_train.jsonl"
    chat_file.write_text(
        _training_row("60 cookies shared equally by 12 kids. how many each", "60/12") + "\n",
        encoding="utf-8",
    )
    one_digit_prompt = training_coverage_for_prompt(
        "7 cookies shared equally by 3 kids. how many each", "7/3", (chat_file,)
    )
    two_digit_prompt = training_coverage_for_prompt(
        "7 cookies shared equally by 3 kids. how many each", "70/30", (chat_file,)
    )
    # The only training row is "60/12" with digit lengths (2, 2).
    assert one_digit_prompt.template_and_operator_rows == 1
    assert one_digit_prompt.template_operator_digit_lengths_rows == 0  # (1, 1) does not match (2, 2)
    assert two_digit_prompt.template_operator_digit_lengths_rows == 1  # (2, 2) matches (2, 2)


def test_missing_training_file_reports_coverage_unknown_not_zero(tmp_path: Path) -> None:
    present = tmp_path / "chat_train.jsonl"
    present.write_text(_training_row("1 apple and 2 pears", "1+2") + "\n", encoding="utf-8")
    missing = tmp_path / "does_not_exist.jsonl"

    report = training_coverage_for_prompt("3 apples and 4 pears", "3+4", training_file_paths=(present, missing))

    assert report.status == COVERAGE_UNKNOWN
    assert report.template_rows is None
    assert report.template_and_operator_rows is None
    assert report.template_operator_digit_lengths_rows is None
    assert report.missing_training_files == (str(missing),)


def test_malformed_training_line_fails_fast_with_line_number(tmp_path: Path) -> None:
    broken = tmp_path / "broken.jsonl"
    broken.write_text(_training_row("1 and 2", "1+2") + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.jsonl:2"):
        training_coverage_for_prompt("1 and 2", "1+2", training_file_paths=(broken,))


def test_empty_gold_expression_is_refused() -> None:
    with pytest.raises(ValueError, match="gold"):
        build_prompt_coverage_keys("5 apples", "   ")


# ---------------------------------------------------------------------------------------------------------------------
# F83 neighborhood generator
# ---------------------------------------------------------------------------------------------------------------------

DIVISION_ROW = FailingRow(
    row_id="selection-fixture-0001",
    user_text="60 cookies shared equally by 12 kids. how many each",
    calc_expression="60/12",
)
ADDITION_ROW = FailingRow(
    row_id="selection-fixture-0002",
    user_text="i have 48 apples and get 78 more. how many now",
    calc_expression="48+78",
)


def test_every_accepted_variant_answer_is_recomputed_by_the_evaluator() -> None:
    result = generate_verified_neighborhood(ADDITION_ROW, maximum_variants=10)
    assert len(result.accepted) > 0
    for variant in result.accepted:
        assert variant.answer_text == str(evaluate_expression(variant.calc_expression))
        assert variant.answer_text != "ERR"


def test_digit_change_keeps_operator_and_digit_count() -> None:
    result = generate_verified_neighborhood(DIVISION_ROW, maximum_variants=10)
    digit_changes = [v for v in result.accepted if v.lineage_transformation_type == TRANSFORMATION_DIGIT_CHANGE]
    assert digit_changes
    for variant in digit_changes:
        assert variant.calc_expression.count("/") == 1
        left, right = variant.calc_expression.split("/")
        assert len(left) == 2 and len(right) == 2


def test_same_length_digit_change_preserves_leading_zero_width() -> None:
    row = FailingRow(
        row_id="selection-fixture-leading-zero",
        user_text="07 red and 03 blue",
        calc_expression="07+03",
    )
    result = generate_verified_neighborhood(row, maximum_variants=10)
    variants = [v for v in result.accepted if v.lineage_transformation_type == TRANSFORMATION_DIGIT_CHANGE]
    assert variants
    assert all(tuple(len(part) for part in v.calc_expression.split("+")) == (2, 2) for v in variants)
    assert all(v.answer_text == str(evaluate_expression(v.calc_expression)) for v in variants)


def test_length_plus_and_minus_one_variants_have_the_expected_digit_counts() -> None:
    result = generate_verified_neighborhood(DIVISION_ROW, maximum_variants=10)
    plus_one = [v for v in result.accepted if v.lineage_transformation_type == TRANSFORMATION_DIGIT_LENGTH_PLUS_ONE]
    minus_one = [v for v in result.accepted if v.lineage_transformation_type == TRANSFORMATION_DIGIT_LENGTH_MINUS_ONE]
    assert plus_one and minus_one
    assert all(len(v.calc_expression.split("/")[0]) == 3 or len(v.calc_expression.split("/")[1]) == 3 for v in plus_one)
    assert all(
        len(v.calc_expression.split("/")[0]) == 1 or len(v.calc_expression.split("/")[1]) == 1 for v in minus_one
    )


def test_swap_is_only_generated_for_commutative_operators() -> None:
    division = generate_verified_neighborhood(DIVISION_ROW, maximum_variants=20)
    assert all(v.lineage_transformation_type != TRANSFORMATION_SWAP_COMMUTATIVE_OPERANDS for v in division.accepted)

    addition = generate_verified_neighborhood(ADDITION_ROW, maximum_variants=20)
    swaps = [v for v in addition.accepted if v.lineage_transformation_type == TRANSFORMATION_SWAP_COMMUTATIVE_OPERANDS]
    assert len(swaps) == 1
    assert swaps[0].calc_expression == "78+48"
    assert swaps[0].user_text == "i have 78 apples and get 48 more. how many now"
    assert swaps[0].answer_text == "126"


def test_phrasing_change_keeps_the_expression_and_changes_the_text() -> None:
    result = generate_verified_neighborhood(ADDITION_ROW, maximum_variants=20)
    phrasing = [v for v in result.accepted if v.lineage_transformation_type == TRANSFORMATION_PHRASING_CHANGE]
    assert phrasing
    for variant in phrasing:
        assert variant.calc_expression == "48+78"
        assert variant.user_text != ADDITION_ROW.user_text


def test_overflowing_variant_is_rejected_with_reason_and_never_accepted() -> None:
    # 4000000*2 = 8000000 fits; changing the 2 to 3 gives 12000000, outside the signed 24-bit range.
    overflow_row = FailingRow(
        row_id="selection-fixture-0003",
        user_text="4000000 boxes with 2 apples each. how many apples",
        calc_expression="4000000*2",
    )
    result = generate_verified_neighborhood(overflow_row, maximum_variants=20)
    assert any("CalcRangeError" in r.reason for r in result.rejected)
    for variant in result.accepted:
        assert variant.answer_text != "ERR"
        assert int(variant.answer_text) <= (1 << 23) - 1


def test_failing_row_whose_expression_does_not_verify_is_refused() -> None:
    with pytest.raises(ValueError, match="does not verify"):
        generate_verified_neighborhood(
            FailingRow(row_id="bad", user_text="five apples", calc_expression="5+*2"),
            maximum_variants=5,
        )


def test_maximum_variants_caps_the_accepted_list_and_no_duplicates_are_kept() -> None:
    result = generate_verified_neighborhood(ADDITION_ROW, maximum_variants=5)
    assert len(result.accepted) == 5
    keys = {(v.user_text, v.calc_expression) for v in result.accepted}
    assert len(keys) == len(result.accepted)
    assert (ADDITION_ROW.user_text, ADDITION_ROW.calc_expression) not in keys


def test_lineage_is_kept_in_the_training_row_and_generation_is_deterministic() -> None:
    first = generate_verified_neighborhood(DIVISION_ROW, maximum_variants=6)
    second = generate_verified_neighborhood(DIVISION_ROW, maximum_variants=6)
    assert first == second
    row = to_training_row(first.accepted[0])
    assert row["lineage"] == {
        "parent_row_id": DIVISION_ROW.row_id,
        "transformation_type": first.accepted[0].lineage_transformation_type,
    }
    assert row["turns"][1]["text"] == f"<calc>{first.accepted[0].calc_expression}</calc>{first.accepted[0].answer_text}"


# ---------------------------------------------------------------------------------------------------------------------
# F84 dream round ledger
# ---------------------------------------------------------------------------------------------------------------------


def _verdicts(failure_rows: int, replay_rows: int, rejected: int = 0) -> list[dict]:
    rows: list[dict] = []
    for index in range(failure_rows):
        rows.append(
            {"row_id": f"f{index}", "bucket": "A", "source": "failure_bucket", "verdict": "accepted", "reason": ""}
        )
    for index in range(replay_rows):
        rows.append(
            {"row_id": f"o{index}", "bucket": "passing", "source": "replay", "verdict": "accepted", "reason": ""}
        )
    for index in range(rejected):
        rows.append(
            {"row_id": f"r{index}", "bucket": "A", "source": "failure_bucket", "verdict": "rejected", "reason": "ERR"}
        )
    return rows


def test_thirty_seventy_round_is_accepted_and_read_back(tmp_path: Path) -> None:
    ledger = tmp_path / "dream_rounds.jsonl"
    record = append_dream_round(
        ledger,
        round_id="E042-R1",
        failure_buckets=("A",),
        row_verdicts=_verdicts(failure_rows=30, replay_rows=70, rejected=2),
        bucket_counts_before={"A": 40, "passing": 0},
        bucket_counts_after={"A": 31, "passing": 0},
    )
    assert record["status"] == "accepted"
    assert record["accepted_row_count"] == 100
    assert record["rejected_row_count"] == 2
    assert record["replay_quota"]["replay_row_count"] == 70
    assert record["replay_quota"]["failure_bucket_row_count"] == 30
    assert record["replay_quota"]["required_replay_row_count"] == 70
    assert record["replay_quota"]["passed"] is True
    assert read_dream_rounds(ledger) == [record]


def test_round_records_incumbent_settings_gates_and_token_replay_fraction(tmp_path: Path) -> None:
    rows = _verdicts(failure_rows=3, replay_rows=7)
    for row in rows:
        row["token_count"] = 20 if row["source"] == "replay" else 10
    record = append_dream_round(
        tmp_path / "rounds.jsonl",
        round_id="R-meta",
        failure_buckets=("A",),
        row_verdicts=rows,
        bucket_counts_before={"A": 8},
        bucket_counts_after={"A": 5},
        input_incumbent="sha256:incumbent",
        training_settings={"iterations": 50, "seed": 17},
        gate_results={"verified_answers": True, "selection_trial": True},
    )
    assert record["input_incumbent"] == "sha256:incumbent"
    assert record["generated_row_count"] == 10
    assert record["training_settings"] == {"iterations": 50, "seed": 17}
    assert record["gate_results_passed"] is True
    assert record["replay_quota"]["replay_token_fraction"] == pytest.approx(140 / 170)
    assert record["replay_quota"]["failure_bucket_token_fraction"] == pytest.approx(30 / 170)


def test_failed_gate_is_persisted_as_rejected_and_never_accepted(tmp_path: Path) -> None:
    ledger = tmp_path / "rounds.jsonl"
    with pytest.raises(RoundGateViolation, match="rejected_gate"):
        append_dream_round(
            ledger,
            round_id="R-gate-fail",
            failure_buckets=("A",),
            row_verdicts=_verdicts(failure_rows=3, replay_rows=7),
            bucket_counts_before={"A": 8},
            bucket_counts_after={"A": 5},
            gate_results={"verified_answers": False},
        )
    assert read_dream_rounds(ledger)[0]["status"] == "rejected_gate"


def test_seventy_thirty_round_is_rejected_as_rejected_replay_quota(tmp_path: Path) -> None:
    ledger = tmp_path / "dream_rounds.jsonl"
    with pytest.raises(ReplayQuotaViolation, match="replay quota"):
        append_dream_round(
            ledger,
            round_id="R-70-30",
            failure_buckets=("A",),
            row_verdicts=_verdicts(failure_rows=70, replay_rows=30),
            bucket_counts_before={"A": 9},
            bucket_counts_after={"A": 5},
        )
    rounds = read_dream_rounds(ledger)
    assert len(rounds) == 1
    assert rounds[0]["status"] == "rejected_replay_quota"
    assert rounds[0]["replay_quota"]["passed"] is False
    assert rounds[0]["replay_quota"]["required_replay_row_count"] == 70


def test_replay_quota_boundary_uses_integer_rounding_up(tmp_path: Path) -> None:
    ledger = tmp_path / "dream_rounds.jsonl"
    # 9 accepted rows: 70% of 9 is 6.3, rounded up to 7 replay rows. Six replay rows must fail, seven must pass.
    with pytest.raises(ReplayQuotaViolation):
        append_dream_round(
            ledger,
            round_id="six-replay-of-nine",
            failure_buckets=("A",),
            row_verdicts=_verdicts(failure_rows=3, replay_rows=6),
            bucket_counts_before={"A": 5},
            bucket_counts_after={"A": 4},
        )
    record = append_dream_round(
        ledger,
        round_id="seven-replay-of-nine",
        failure_buckets=("A",),
        row_verdicts=_verdicts(failure_rows=2, replay_rows=7),
        bucket_counts_before={"A": 5},
        bucket_counts_after={"A": 4},
    )
    assert record["status"] == "accepted"
    assert record["replay_quota"]["required_replay_row_count"] == 7


def test_violating_round_is_recorded_as_rejected_and_raises(tmp_path: Path) -> None:
    ledger = tmp_path / "dream_rounds.jsonl"
    with pytest.raises(ReplayQuotaViolation, match="replay"):
        append_dream_round(
            ledger,
            round_id="R-bad",
            failure_buckets=("A", "D"),
            row_verdicts=_verdicts(failure_rows=60, replay_rows=40),
            bucket_counts_before={"A": 9, "D": 3},
            bucket_counts_after={"A": 5, "D": 1},
        )
    rounds = read_dream_rounds(ledger)
    assert len(rounds) == 1
    assert rounds[0]["status"] == "rejected_replay_quota"
    assert rounds[0]["replay_quota"]["passed"] is False


def test_ledger_is_append_only_and_round_ids_are_unique(tmp_path: Path) -> None:
    ledger = tmp_path / "dream_rounds.jsonl"
    append_dream_round(
        ledger,
        round_id="R1",
        failure_buckets=("A",),
        row_verdicts=_verdicts(failure_rows=3, replay_rows=7),
        bucket_counts_before={"A": 4},
        bucket_counts_after={"A": 2},
    )
    first_bytes = ledger.read_bytes()
    with pytest.raises(ValueError, match="R1"):
        append_dream_round(
            ledger,
            round_id="R1",
            failure_buckets=("A",),
            row_verdicts=_verdicts(failure_rows=3, replay_rows=7),
            bucket_counts_before={"A": 4},
            bucket_counts_after={"A": 2},
        )
    assert ledger.read_bytes() == first_bytes


def test_invalid_inputs_are_refused_before_anything_is_written(tmp_path: Path) -> None:
    ledger = tmp_path / "dream_rounds.jsonl"
    with pytest.raises(ValueError, match="verdict"):
        append_dream_round(
            ledger,
            round_id="R-verdict",
            failure_buckets=("A",),
            row_verdicts=[{"row_id": "x", "bucket": "A", "source": "replay", "verdict": "maybe", "reason": ""}],
            bucket_counts_before={"A": 1},
            bucket_counts_after={"A": 0},
        )
    with pytest.raises(ValueError, match="source"):
        append_dream_round(
            ledger,
            round_id="R-source",
            failure_buckets=("A",),
            row_verdicts=[{"row_id": "x", "bucket": "A", "source": "fresh", "verdict": "accepted", "reason": ""}],
            bucket_counts_before={"A": 1},
            bucket_counts_after={"A": 0},
        )
    with pytest.raises(ValueError, match="not declared"):
        append_dream_round(
            ledger,
            round_id="R-undeclared",
            failure_buckets=("A",),
            row_verdicts=[
                {"row_id": "x", "bucket": "D", "source": "failure_bucket", "verdict": "accepted", "reason": ""}
            ],
            bucket_counts_before={"D": 1},
            bucket_counts_after={"D": 0},
        )
    with pytest.raises(ValueError, match="non-negative"):
        append_dream_round(
            ledger,
            round_id="R-negative",
            failure_buckets=("A",),
            row_verdicts=_verdicts(failure_rows=0, replay_rows=2),
            bucket_counts_before={"A": -1},
            bucket_counts_after={"A": 0},
        )
    assert not ledger.exists()


def test_reading_a_missing_ledger_returns_no_rounds(tmp_path: Path) -> None:
    assert read_dream_rounds(tmp_path / "absent.jsonl") == []


# ---------------------------------------------------------------------------------------------------------------------
# F86 round stop advisor
# ---------------------------------------------------------------------------------------------------------------------

NOISE_RULE = NoiseRule(minimum_rows_drop_per_bucket=3)


def _round(round_id: str, before: int, after: int, status: str = "accepted") -> dict:
    return {
        "round_id": round_id,
        "status": status,
        "failure_buckets": ["A"],
        "bucket_counts_before": {"A": before},
        "bucket_counts_after": {"A": after},
    }


def test_round_without_bucket_gain_under_noise_rule_is_flagged_and_stop_is_advised() -> None:
    advice = advise_on_dream_rounds([_round("R1", before=40, after=39)], NOISE_RULE)
    assert advice.advice == "stop_recommended"
    assert advice.round_flags[0].round_id == "R1"
    assert advice.round_flags[0].has_bucket_gain is False
    assert any("R1" in reason and "no bucket gain" in reason for reason in advice.reasons)


def test_drop_exactly_at_the_noise_threshold_counts_as_gain() -> None:
    at_threshold = advise_on_dream_rounds([_round("R1", before=40, after=37)], NOISE_RULE)
    below_threshold = advise_on_dream_rounds([_round("R1", before=40, after=38)], NOISE_RULE)
    assert at_threshold.round_flags[0].has_bucket_gain is True
    assert below_threshold.round_flags[0].has_bucket_gain is False


def test_three_accepted_rounds_trigger_the_cap_even_with_gains() -> None:
    assert MAXIMUM_ACCEPTED_ROUNDS == 3
    rounds = [_round("R1", 40, 30), _round("R2", 30, 20), _round("R3", 20, 10)]
    advice = advise_on_dream_rounds(rounds, NOISE_RULE)
    assert advice.advice == "stop_recommended"
    assert any("3 accepted rounds" in reason for reason in advice.reasons)
    assert all(flag.has_bucket_gain for flag in advice.round_flags)


def test_gains_before_the_cap_mean_continue() -> None:
    advice = advise_on_dream_rounds([_round("R1", 40, 30), _round("R2", 30, 20)], NOISE_RULE)
    assert advice.advice == "continue"
    assert advice.reasons == ()


def test_rejected_rounds_are_ignored_by_the_advisor() -> None:
    rounds = [_round("R1", 40, 30), _round("Rbad", 30, 30, status="rejected_replay_quota")]
    advice = advise_on_dream_rounds(rounds, NOISE_RULE)
    assert advice.accepted_round_count == 1
    assert advice.attempted_round_count == 2
    assert advice.rejected_round_count == 1
    assert advice.advice == "continue"


def test_advisor_is_advisory_only() -> None:
    advice = advise_on_dream_rounds([_round("R1", 40, 40)], NOISE_RULE)
    assert advice.advisory_only is True


def test_noise_rule_must_be_a_positive_row_count() -> None:
    with pytest.raises(ValueError, match="minimum_rows_drop_per_bucket"):
        NoiseRule(minimum_rows_drop_per_bucket=0)


def test_round_missing_a_declared_failure_bucket_fails_fast() -> None:
    broken = {
        "round_id": "R1",
        "status": "accepted",
        "failure_buckets": ["A", "D"],
        "bucket_counts_before": {"A": 4, "D": 2},
        "bucket_counts_after": {"A": 0, "D": 0},
    }
    broken["bucket_counts_after"].pop("D")
    with pytest.raises(ValueError, match="D"):
        advise_on_dream_rounds([broken], NOISE_RULE)
