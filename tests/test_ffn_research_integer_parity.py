"""R41 stage-level integer parity and R42 provenance-gated QAT-versus-integer gap.

Every fixture is synthetic and hand-built. Expected values are written as literals derived by hand
(comments show the arithmetic), never by calling the implementation under test.
"""

from __future__ import annotations

import copy
import json
import sys

import pytest

from tools.ffn_observatory.research import integer_parity_cli
from tools.ffn_observatory.research.integer_parity import (
    INTEGER_EXECUTION_PATH,
    INTEGER_RUNNER_KIND,
    QAT_EXECUTION_PATH,
    QAT_RUNNER_KIND,
    accuracy_gap,
    compare_outputs,
    compare_stage_traces,
    load_stage_plan,
    provenance_problems,
    read_side_file,
)

STAGES = [
    {"stage_name": "embedding", "op_name": "table_lookup", "comparison": "exact_integer"},
    {"stage_name": "qkv_projection", "op_name": "int8_matmul", "comparison": "exact_integer"},
    {
        "stage_name": "router_logits",
        "op_name": "float_reference_matmul",
        "comparison": "float_tolerance",
        "absolute_tolerance": 0.001,
        "justification": "fixture: float reference rounding bound",
    },
    {
        "stage_name": "relu_squared_expert",
        "op_name": "expert_activation",
        "comparison": "exact_integer",
        "semantic_difference_id": "relu_squared_expert_signed_square",
    },
    {"stage_name": "logits", "op_name": "output_matmul", "comparison": "exact_integer"},
]
PLAN = {"schema": "ffn_stage_plan_v1", "stages": STAGES}
POSITIONS = [("r1", 0), ("r1", 1), ("r2", 0)]


def capture(row, token, stage, values, *, unit=None, scale=None, mask=None):
    unit = unit or ("float_reference" if stage == "router_logits" else "int8_code")
    return {
        "record_type": "stage_capture",
        "row_id": row,
        "token_index": token,
        "stage_name": stage,
        "status": "captured",
        "values": list(values),
        "shape": [len(values)],
        "unit": unit,
        "scale": scale,
        "rounding": "round_half_away",
        "accumulator_bits": 24,
        "mask": mask,
        "router_decision": None,
        "origin": "model",
    }


def unavailable(row, token, stage, reason="runner did not expose this stage"):
    return {
        "record_type": "stage_capture",
        "row_id": row,
        "token_index": token,
        "stage_name": stage,
        "status": "unavailable",
        "unavailable_reason": reason,
        "values": None,
    }


def fixture_values(row, token, stage_index, stage):
    row_digit = 1 if row == "r1" else 2
    if stage["comparison"] == "float_tolerance":
        return [0.25 * (k + 1) for k in range(4)]
    return [stage_index * 100 + token * 10 + row_digit * 1000 + k for k in range(4)]


def build_traces():
    qat, integer = [], []
    for row, token in POSITIONS:
        for stage_index, stage in enumerate(STAGES):
            values = fixture_values(row, token, stage_index, stage)
            qat.append(capture(row, token, stage["stage_name"], values))
            integer.append(capture(row, token, stage["stage_name"], values))
    return qat, integer


def replace_record(records, row, token, stage, replacement):
    out = []
    for record in records:
        if (record["row_id"], record["token_index"], record["stage_name"]) == (row, token, stage):
            out.append(replacement)
        else:
            out.append(record)
    assert len(out) == len(records)
    return out


def find(cells, row, token, stage):
    matches = [c for c in cells if (c["row_id"], c["token_index"], c["stage_name"]) == (row, token, stage)]
    assert len(matches) == 1
    return matches[0]


# ---------------------------------------------------------------- R41: stage parity


def test_identical_traces_match_and_only_then_claim_stage_parity():
    qat, integer = build_traces()
    report = compare_stage_traces(PLAN, qat, integer)
    assert report["status"] == "matched"
    assert report["global_parity_claim"] is True
    assert report["cell_counts"] == {"match": 15, "mismatch": 0, "semantic_mismatch": 0, "unavailable": 0}
    assert report["earliest_divergence"] is None
    assert report["final_outputs_used"] is False
    assert report["labels"] == {"qat": "[host]", "integer": "[host-int]"}


def test_planted_divergence_localises_to_stage_row_token_and_element():
    qat, integer = build_traces()
    corrupted = list(integer[1]["values"])  # r1 token 0 qkv_projection
    corrupted[2] += 1
    integer = replace_record(integer, "r1", 0, "qkv_projection", capture("r1", 0, "qkv_projection", corrupted))
    report = compare_stage_traces(PLAN, qat, integer)
    assert report["status"] == "diverged"
    assert report["global_parity_claim"] is False
    earliest = report["earliest_divergence"]
    assert (earliest["row_id"], earliest["token_index"], earliest["stage_name"]) == ("r1", 0, "qkv_projection")
    assert earliest["first_differing_element_index"] == 2
    assert earliest["status"] == "mismatch"
    assert earliest["reason"] == "value"
    # Only the planted cell diverges; the cells after it in the same row are still compared and matched.
    assert find(report["cells"], "r1", 0, "embedding")["status"] == "match"
    assert find(report["cells"], "r1", 0, "router_logits")["status"] == "match"
    assert report["cell_counts"]["mismatch"] == 1
    assert report["earliest_divergence_by_row"]["r1"]["stage_name"] == "qkv_projection"
    assert "r2" not in report["earliest_divergence_by_row"]


def test_earliest_divergence_uses_position_order_before_stage_order():
    qat, integer = build_traces()
    # A late-stage mismatch at r1 token 1 comes before an early-stage mismatch at r2 token 0,
    # because token 1 of row r1 executes before row r2 starts.
    early_stage_later_position = replace_record(
        integer, "r2", 0, "embedding", capture("r2", 0, "embedding", [9, 9, 9, 9])
    )
    logits_values = fixture_values("r1", 1, 4, STAGES[4])
    logits_values[3] += 1  # planted at element index 3
    both = replace_record(early_stage_later_position, "r1", 1, "logits", capture("r1", 1, "logits", logits_values))
    report = compare_stage_traces(PLAN, qat, both)
    assert report["earliest_divergence"]["row_id"] == "r1"
    assert report["earliest_divergence"]["token_index"] == 1
    assert report["earliest_divergence"]["stage_name"] == "logits"
    assert report["earliest_divergence"]["first_differing_element_index"] == 3
    assert report["earliest_divergence_by_row"]["r2"]["stage_name"] == "embedding"


def test_unavailable_stage_is_unavailable_never_equal_and_blocks_the_parity_claim():
    qat, integer = build_traces()
    for row, token in POSITIONS:
        integer = replace_record(integer, row, token, "router_logits", unavailable(row, token, "router_logits"))
    report = compare_stage_traces(PLAN, qat, integer)
    assert report["status"] == "unavailable"
    assert report["global_parity_claim"] is False
    assert report["cell_counts"] == {"match": 12, "mismatch": 0, "semantic_mismatch": 0, "unavailable": 3}
    cell = find(report["cells"], "r2", 0, "router_logits")
    assert cell["status"] == "unavailable"
    assert cell["reason"] == "integer:runner did not expose this stage"


def test_null_values_are_unavailable_while_real_zeros_still_match():
    # Real float zeros on both sides compare equal; the same stage recorded as unavailable on one side
    # must not compare equal to a zero. Missing and zero are different states.
    qat, integer = build_traces()
    zeros = [
        {
            "record_type": "stage_capture",
            "row_id": "r1",
            "token_index": 0,
            "stage_name": "router_logits",
            "status": "captured",
            "values": [0.0, 0.0],
            "shape": [2],
            "unit": "float_reference",
            "scale": None,
            "rounding": None,
            "accumulator_bits": None,
            "mask": None,
            "router_decision": None,
            "origin": "model",
        }
    ]
    qat = replace_record(qat, "r1", 0, "router_logits", zeros[0])
    integer = replace_record(integer, "r1", 0, "router_logits", zeros[0])
    assert compare_stage_traces(PLAN, qat, integer)["status"] == "matched"
    integer = replace_record(integer, "r1", 0, "router_logits", unavailable("r1", 0, "router_logits"))
    report = compare_stage_traces(PLAN, qat, integer)
    assert find(report["cells"], "r1", 0, "router_logits")["status"] == "unavailable"
    assert report["status"] == "unavailable"


def test_unavailable_stage_before_divergence_is_counted_in_the_same_row():
    qat, integer = build_traces()
    integer = replace_record(integer, "r1", 0, "embedding", unavailable("r1", 0, "embedding"))
    integer = replace_record(integer, "r1", 0, "qkv_projection", capture("r1", 0, "qkv_projection", [0, 0, 0, 0]))
    report = compare_stage_traces(PLAN, qat, integer)
    assert report["earliest_divergence"]["stage_name"] == "qkv_projection"
    assert report["unavailable_cells_before_earliest_divergence_in_its_row"] == 1


def test_missing_capture_is_not_emitted_and_reported_as_unavailable():
    qat, integer = build_traces()
    integer = [r for r in integer if (r["row_id"], r["token_index"], r["stage_name"]) != ("r1", 1, "logits")]
    report = compare_stage_traces(PLAN, qat, integer)
    cell = find(report["cells"], "r1", 1, "logits")
    assert cell["status"] == "unavailable"
    assert cell["reason"] == "integer:not_emitted"
    assert report["status"] == "unavailable"


def test_tolerance_stage_accepts_within_bound_and_refuses_beyond_it():
    qat, integer = build_traces()
    within = capture("r1", 0, "router_logits", [0.2509, 0.5, 0.75, 1.0])  # |diff| 0.0009 <= 0.001
    beyond = capture("r1", 0, "router_logits", [0.2520, 0.5, 0.75, 1.0])  # |diff| 0.0020 > 0.001
    assert (
        find(
            compare_stage_traces(PLAN, qat, replace_record(integer, "r1", 0, "router_logits", within))["cells"],
            "r1",
            0,
            "router_logits",
        )["status"]
        == "match"
    )
    report = compare_stage_traces(PLAN, qat, replace_record(integer, "r1", 0, "router_logits", beyond))
    cell = find(report["cells"], "r1", 0, "router_logits")
    assert cell["status"] == "mismatch"
    assert cell["first_differing_element_index"] == 0


def test_declared_semantic_difference_is_labelled_not_generic_mismatch():
    qat, integer = build_traces()
    integer = replace_record(
        integer, "r2", 0, "relu_squared_expert", capture("r2", 0, "relu_squared_expert", [-1, 2, 3, 4])
    )
    report = compare_stage_traces(PLAN, qat, integer)
    assert report["earliest_divergence"]["status"] == "semantic_mismatch"
    cell = find(report["cells"], "r2", 0, "relu_squared_expert")
    assert cell["semantic_difference_id"] == "relu_squared_expert_signed_square"
    assert report["cell_counts"]["semantic_mismatch"] == 1
    assert report["cell_counts"]["mismatch"] == 0
    assert report["status"] == "diverged"


def test_metadata_mismatch_on_scale_is_a_divergence_with_named_field():
    qat, integer = build_traces()
    rescaled = capture("r1", 1, "qkv_projection", fixture_values("r1", 1, 1, STAGES[1]), scale=0.5)
    report = compare_stage_traces(PLAN, qat, replace_record(integer, "r1", 1, "qkv_projection", rescaled))
    cell = find(report["cells"], "r1", 1, "qkv_projection")
    assert cell["status"] == "mismatch"
    assert cell["reason"] == "metadata:scale"


def test_exact_stage_refuses_non_integer_values_instead_of_comparing_them():
    qat, integer = build_traces()
    bad = capture("r1", 0, "embedding", [1.5, 2, 3, 4])
    with pytest.raises(ValueError, match="non-integer values"):
        compare_stage_traces(PLAN, replace_record(qat, "r1", 0, "embedding", bad), integer)


def test_null_element_and_null_values_on_captured_stage_are_refused():
    qat, integer = build_traces()
    with_null = capture("r1", 0, "embedding", [1, None, 3, 4])
    with pytest.raises(ValueError, match="null is not zero"):
        compare_stage_traces(PLAN, replace_record(qat, "r1", 0, "embedding", with_null), integer)
    captured_without_values = {**capture("r1", 0, "embedding", [1, 2, 3, 4]), "values": None}
    with pytest.raises(ValueError, match="captured with no values"):
        compare_stage_traces(PLAN, replace_record(qat, "r1", 0, "embedding", captured_without_values), integer)


def test_unavailable_capture_that_carries_values_is_refused():
    qat, integer = build_traces()
    contradictory = {**unavailable("r1", 0, "embedding"), "values": [0, 0, 0, 0]}
    with pytest.raises(ValueError, match="null is not zero"):
        compare_stage_traces(PLAN, qat, replace_record(integer, "r1", 0, "embedding", contradictory))


def test_capture_for_undeclared_stage_and_duplicate_capture_are_refused():
    qat, integer = build_traces()
    with pytest.raises(ValueError, match="undeclared stage"):
        compare_stage_traces(PLAN, qat, integer + [capture("r1", 0, "invented_stage", [1])])
    with pytest.raises(ValueError, match="duplicate integer capture"):
        compare_stage_traces(PLAN, qat, integer + [integer[0]])


def test_row_positions_present_on_one_side_only_are_an_alignment_error():
    qat, integer = build_traces()
    # Dropping one stage keeps the (row, token) position set; dropping the whole last position does not.
    with pytest.raises(ValueError, match="positions differ"):
        compare_stage_traces(PLAN, qat, integer[: -len(STAGES)])


def test_final_outputs_cannot_stand_in_for_stage_captures():
    with pytest.raises(ValueError, match="no QAT stage captures"):
        compare_stage_traces(PLAN, [], [])


def test_final_output_agreement_never_claims_global_parity():
    same = [{"row_id": "a", "output": [1, 2]}]
    report = compare_outputs(same, copy.deepcopy(same))
    assert report["final_output_agreement"] is True
    assert report["global_parity_claim"] is False


def test_stage_plan_refuses_unjustified_tolerance_and_unregistered_semantic_ids():
    base = {"schema": "ffn_stage_plan_v1"}
    with pytest.raises(ValueError, match="justification"):
        load_stage_plan(
            {
                **base,
                "stages": [
                    {"stage_name": "s", "op_name": "o", "comparison": "float_tolerance", "absolute_tolerance": 0.1}
                ],
            }
        )
    with pytest.raises(ValueError, match="finite number"):
        load_stage_plan(
            {
                **base,
                "stages": [
                    {
                        "stage_name": "s",
                        "op_name": "o",
                        "comparison": "float_tolerance",
                        "absolute_tolerance": -0.1,
                        "justification": "x",
                    }
                ],
            }
        )
    with pytest.raises(ValueError, match="unregistered semantic"):
        load_stage_plan(
            {
                **base,
                "stages": [
                    {
                        "stage_name": "s",
                        "op_name": "o",
                        "comparison": "exact_integer",
                        "semantic_difference_id": "made_up",
                    }
                ],
            }
        )
    with pytest.raises(ValueError, match="duplicate stage_name"):
        load_stage_plan({**base, "stages": [STAGES[0], STAGES[0]]})
    with pytest.raises(ValueError, match="at least one stage"):
        load_stage_plan({**base, "stages": []})


# ---------------------------------------------------------------- R42: provenance and paired gap


def provenance(kind=INTEGER_RUNNER_KIND, path=INTEGER_EXECUTION_PATH, tokenizer="a" * 64):
    return {
        "runner_name": "fixture-runner",
        "runner_kind": kind,
        "execution_path": path,
        "runner_git_commit": "abc1234",
        "tokenizer_sha256": tokenizer,
        "grammar_sha256": "b" * 64,
        "runtime_injection_sha256": "c" * 64,
        "evaluator_sha256": "d" * 64,
    }


def qat_provenance():
    return provenance(QAT_RUNNER_KIND, QAT_EXECUTION_PATH)


def paired_rows(qat_only, integer_only, both_correct, both_wrong, *, integer_side=False):
    """Build 133 paired rows from hand-chosen counts; both_correct + both_wrong + discordant = 133."""
    assert qat_only + integer_only + both_correct + both_wrong == 133
    qat, integer = [], []
    index = 0
    for qat_ok, integer_ok, count in (
        (True, True, both_correct),
        (False, False, both_wrong),
        (True, False, qat_only),
        (False, True, integer_only),
    ):
        for _ in range(count):
            row_id = f"s{index:03d}"
            qat.append({"record_type": "outcome", "row_id": row_id, "correct": qat_ok})
            integer.append({"record_type": "outcome", "row_id": row_id, "correct": integer_ok})
            index += 1
    return qat, integer


def test_gap_is_computed_only_with_complete_paired_end_to_end_provenance():
    # Hand counts: qat_only 5, integer_only 2, both correct 71, both wrong 55 (total 133).
    # QAT correct = 71 + 5 = 76; integer correct = 71 + 2 = 73; signed gap = 3 -> E044 run.
    qat, integer = paired_rows(qat_only=5, integer_only=2, both_correct=71, both_wrong=55)
    report = accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())
    assert report["status"] == "complete"
    assert report["qat_correct"] == 76 and report["integer_correct"] == 73
    assert report["paired_counts"] == {
        "both_correct": 71,
        "qat_only_correct": 5,
        "integer_only_correct": 2,
        "both_wrong": 55,
    }
    assert report["signed_gap_rows"] == 3 and report["absolute_gap_rows"] == 3
    assert report["e044_gate"] == "run"
    # Exact McNemar on 7 discordant pairs with 2 in the smaller cell: 2 * (1 + 7 + 21) / 2**7 = 58/128.
    assert report["mcnemar_exact_two_sided_p"] == pytest.approx(58 / 128, abs=1e-12)
    # Wald paired interval: d = 3/133, var = (7 - 9/133) / 133**2, half-width = 1.96 * sqrt(var).
    assert report["paired_difference_rate"] == pytest.approx(3 / 133, abs=1e-12)
    low, high = report["paired_difference_ci95_wald_approximate"]
    # Hand check: 3/133 = 0.0225564; var = 6.9323308/17689 = 0.00039190; sqrt = 0.0197965; x1.96 = 0.0388011.
    assert low == pytest.approx(0.0225564 - 0.0388011, abs=2e-6)
    assert high == pytest.approx(0.0225564 + 0.0388011, abs=2e-6)
    assert report["measurement_labels"] == {"qat": "[host]", "integer": "[host-int]"}


def test_negative_signed_gap_is_skip_even_though_the_absolute_gap_is_three():
    # Adversarial: the integer path is better by 3 rows. Absolute value would wrongly say run.
    qat, integer = paired_rows(qat_only=1, integer_only=4, both_correct=70, both_wrong=58)
    report = accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())
    assert report["signed_gap_rows"] == -3
    assert report["absolute_gap_rows"] == 3
    assert report["e044_gate"] == "skip"


def test_gap_of_two_rows_skips_and_gap_of_three_runs():
    qat, integer = paired_rows(qat_only=2, integer_only=0, both_correct=74, both_wrong=57)
    assert (
        accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())["e044_gate"]
        == "skip"
    )
    qat, integer = paired_rows(qat_only=3, integer_only=0, both_correct=74, both_wrong=56)
    assert (
        accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())["e044_gate"]
        == "run"
    )


def test_missing_integer_provenance_blocks_even_when_counts_show_a_gap():
    qat, integer = paired_rows(qat_only=10, integer_only=0, both_correct=60, both_wrong=63)
    report = accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=None)
    assert report["status"] == "blocked"
    assert report["e044_gate"] == "blocked"
    assert report["signed_gap_rows"] is None
    assert report["qat_correct"] is None
    assert "integer: provenance missing" in report["blocked_reasons"]


def test_primitive_integer_operator_records_are_refused_as_runner_evidence():
    qat, integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    primitive = provenance(kind="primitive_integer_op", path="single_operator")
    report = accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=primitive)
    assert report["status"] == "blocked"
    assert any("runner_kind must be" in reason for reason in report["blocked_reasons"])
    assert any("execution_path must be" in reason for reason in report["blocked_reasons"])


def test_paired_sides_with_different_tokenizer_digests_are_blocked():
    qat, integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    report = accuracy_gap(
        qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance(tokenizer="e" * 64)
    )
    assert report["status"] == "blocked"
    assert "paired provenance mismatch on tokenizer_sha256" in report["blocked_reasons"]


def test_integer_inference_unavailable_blocks_the_gate_without_counts():
    qat, _integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    report = accuracy_gap(qat, None, qat_provenance=qat_provenance(), integer_provenance=None)
    assert report["status"] == "blocked"
    assert report["e044_gate"] == "blocked"
    assert any("integer inference unavailable" in reason for reason in report["blocked_reasons"])


def test_null_correctness_is_unavailable_not_counted_as_wrong():
    # If the null were read as False, the gap would be 3 (qat 76 vs integer 73 with that row wrong).
    # It must block instead of producing any gap.
    qat, integer = paired_rows(qat_only=5, integer_only=2, both_correct=71, both_wrong=55)
    integer[0] = {"record_type": "outcome", "row_id": integer[0]["row_id"], "correct": None}
    report = accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())
    assert report["status"] == "blocked"
    assert report["signed_gap_rows"] is None
    assert any("null correctness on integer row" in reason for reason in report["blocked_reasons"])


def test_mode_mismatch_and_wrong_row_counts_are_refused():
    qat, integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    qat[0]["mode"] = "greedy"
    integer[0]["mode"] = "sampled"
    with pytest.raises(ValueError, match="same mode"):
        accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())
    qat, integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    with pytest.raises(ValueError, match="expected 133"):
        accuracy_gap(qat[:132], integer[:132], qat_provenance=qat_provenance(), integer_provenance=provenance())


def test_duplicate_row_ids_are_refused():
    qat, integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    integer[1] = dict(integer[1], row_id=integer[0]["row_id"])
    with pytest.raises(ValueError, match="duplicate row_id"):
        accuracy_gap(qat, integer, qat_provenance=qat_provenance(), integer_provenance=provenance())


def test_provenance_hashes_must_be_full_lowercase_sha256_and_commit_hex():
    assert (
        provenance_problems(provenance(), runner_kind=INTEGER_RUNNER_KIND, execution_path=INTEGER_EXECUTION_PATH) == []
    )
    bad = dict(provenance(), tokenizer_sha256="A" * 64, grammar_sha256="b" * 63, runner_git_commit="xyz")
    problems = provenance_problems(bad, runner_kind=INTEGER_RUNNER_KIND, execution_path=INTEGER_EXECUTION_PATH)
    assert any(p.startswith("tokenizer_sha256") for p in problems)
    assert any(p.startswith("grammar_sha256") for p in problems)
    assert any(p.startswith("runner_git_commit") for p in problems)


# ---------------------------------------------------------------- side files and CLI


def write_side(path, side, records, provenance_block=None, label=None, header_side=None):
    header = {
        "record_type": "run_header",
        "schema": "ffn_integer_parity_side_v1",
        "side": header_side or side,
        "label": label or {"qat": "[host]", "integer": "[host-int]"}[side],
        "provenance": provenance_block,
    }
    path.write_text("\n".join(json.dumps(line) for line in [header, *records]) + "\n", encoding="utf-8")
    return path


def test_side_file_must_declare_its_side_and_label(tmp_path):
    qat, _ = paired_rows(qat_only=0, integer_only=0, both_correct=133, both_wrong=0)
    wrong_side = write_side(tmp_path / "a.jsonl", "qat", qat, header_side="integer")
    with pytest.raises(ValueError, match="declares side"):
        read_side_file(wrong_side, "qat")
    wrong_label = write_side(tmp_path / "b.jsonl", "integer", qat, label="[host]")
    with pytest.raises(ValueError, match="must carry label"):
        read_side_file(wrong_label, "integer")
    headerless = tmp_path / "c.jsonl"
    headerless.write_text(json.dumps(qat[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="run_header"):
        read_side_file(headerless, "qat")


def test_cli_gap_exits_two_and_prints_blocked_when_integer_provenance_is_absent(tmp_path, capsys, monkeypatch):
    qat, integer = paired_rows(qat_only=5, integer_only=0, both_correct=70, both_wrong=58)
    qat_path = write_side(tmp_path / "qat.jsonl", "qat", qat, provenance_block=qat_provenance())
    integer_path = write_side(tmp_path / "int.jsonl", "integer", integer, provenance_block=None)
    monkeypatch.setattr(sys, "argv", ["cli", "gap", "--qat", str(qat_path), "--integer", str(integer_path)])
    assert integer_parity_cli.main() == 2
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "blocked" and printed["e044_gate"] == "blocked"


def test_cli_gap_exits_zero_with_complete_provenance(tmp_path, capsys, monkeypatch):
    qat, integer = paired_rows(qat_only=5, integer_only=2, both_correct=71, both_wrong=55)
    qat_path = write_side(tmp_path / "qat.jsonl", "qat", qat, provenance_block=qat_provenance())
    integer_path = write_side(tmp_path / "int.jsonl", "integer", integer, provenance_block=provenance())
    monkeypatch.setattr(sys, "argv", ["cli", "gap", "--qat", str(qat_path), "--integer", str(integer_path)])
    assert integer_parity_cli.main() == 0
    assert json.loads(capsys.readouterr().out)["signed_gap_rows"] == 3


def test_cli_stage_exit_codes_match_diverged_unavailable_and_matched(tmp_path, capsys, monkeypatch):
    qat, integer = build_traces()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(PLAN), encoding="utf-8")
    qat_path = write_side(tmp_path / "qat.jsonl", "qat", qat, provenance_block=None)
    matched_path = write_side(tmp_path / "int_ok.jsonl", "integer", integer)
    diverged = replace_record(integer, "r2", 0, "logits", capture("r2", 0, "logits", [0, 0, 0, 0]))
    diverged_path = write_side(tmp_path / "int_bad.jsonl", "integer", diverged)
    unavailable_records = replace_record(integer, "r2", 0, "logits", unavailable("r2", 0, "logits"))
    unavailable_path = write_side(tmp_path / "int_na.jsonl", "integer", unavailable_records)
    expected = {"int_ok": (matched_path, 0), "int_bad": (diverged_path, 1), "int_na": (unavailable_path, 2)}
    for name, (path, code) in expected.items():
        monkeypatch.setattr(
            sys, "argv", ["cli", "stage", "--plan", str(plan_path), "--qat", str(qat_path), "--integer", str(path)]
        )
        assert integer_parity_cli.main() == code, name
        capsys.readouterr()
