"""R07 paraphrase sweep: approval gating, semantic guards, paired arm identities, scoring hooks, protected guard.

Approval files are synthetic and written into tmp_path. No real approval record exists in the repository, and these
tests never read any evaluation split.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

from tools.ffn_observatory.research.minimal_pairs import (
    GeneratorInputRefused,
    SourceRow,
    protected_fingerprints_from_rows,
    row_content_fingerprint,
)
from tools.ffn_observatory.research.paraphrase_sweep import (
    APPROVED_TEMPLATE_CATALOG,
    ApprovedTemplateSet,
    ParaphraseTemplate,
    TemplateNotApproved,
    load_approved_templates,
    paired_score_table,
    run_paraphrase_sweep,
    score_paraphrase_arms,
    sweep_version_hash,
)


def _write_approval(path, templates, *, status="approved", reviewer="synthetic-reviewer", skip=()):
    records = [
        {
            "template_id": template.template_id,
            "template_version": template.template_version,
            "definition_sha256": template.definition_sha256(),
            "status": status,
            "reviewer": reviewer,
        }
        for template in templates
        if template.template_id not in skip
    ]
    path.write_text(json.dumps({"record_version": 1, "templates": records}), encoding="utf-8")
    return path


@pytest.fixture
def approved(tmp_path):
    approval = _write_approval(tmp_path / "approval.json", APPROVED_TEMPLATE_CATALOG)
    return load_approved_templates(APPROVED_TEMPLATE_CATALOG, approval)


def _row(row_id, expression, role="selection", text="ignored text"):
    return SourceRow(row_id=row_id, user_text=text, calc_expression=expression, split_role=role)


def _ids(arms):
    return {arm.template_id for arm in arms}


# ---------------------------------------------------------------------------------------------------------------------
# Approval gate
# ---------------------------------------------------------------------------------------------------------------------


def test_missing_approval_record_refuses_every_template(tmp_path) -> None:
    with pytest.raises(TemplateNotApproved, match="approval record is missing"):
        load_approved_templates(APPROVED_TEMPLATE_CATALOG, tmp_path / "absent.json")


def test_template_without_an_approval_entry_is_named_in_the_refusal(tmp_path) -> None:
    approval = _write_approval(tmp_path / "a.json", APPROVED_TEMPLATE_CATALOG, skip=("multiply_groups",))
    with pytest.raises(TemplateNotApproved, match="multiply_groups: no approval record"):
        load_approved_templates(APPROVED_TEMPLATE_CATALOG, approval)


@pytest.mark.parametrize("status", ["draft", "rejected", "pending"])
def test_non_approved_status_is_refused(tmp_path, status) -> None:
    approval = _write_approval(tmp_path / "a.json", APPROVED_TEMPLATE_CATALOG, status=status)
    with pytest.raises(TemplateNotApproved, match=f"status is {status!r}"):
        load_approved_templates(APPROVED_TEMPLATE_CATALOG, approval)


def test_approval_without_a_reviewer_is_refused(tmp_path) -> None:
    approval = _write_approval(tmp_path / "a.json", APPROVED_TEMPLATE_CATALOG, reviewer="  ")
    with pytest.raises(TemplateNotApproved, match="no reviewer"):
        load_approved_templates(APPROVED_TEMPLATE_CATALOG, approval)


def test_wording_edited_after_approval_is_refused_even_when_the_version_string_is_kept(tmp_path) -> None:
    approval = _write_approval(tmp_path / "a.json", APPROVED_TEMPLATE_CATALOG)
    edited = list(APPROVED_TEMPLATE_CATALOG)
    edited[0] = dataclasses.replace(edited[0], text_pattern=edited[0].text_pattern + " Hurry.")
    with pytest.raises(TemplateNotApproved, match="definition changed since approval"):
        load_approved_templates(edited, approval)


def test_catalog_size_outside_five_to_ten_is_refused_before_any_approval_is_read(tmp_path) -> None:
    with pytest.raises(ValueError, match="needs 5 to 10 templates"):
        load_approved_templates(APPROVED_TEMPLATE_CATALOG[:4], tmp_path / "unused.json")
    eleven = APPROVED_TEMPLATE_CATALOG + tuple(
        dataclasses.replace(APPROVED_TEMPLATE_CATALOG[0], template_id=f"extra_{i}") for i in range(4)
    )
    with pytest.raises(ValueError, match="needs 5 to 10 templates"):
        load_approved_templates(eleven, tmp_path / "unused.json")


def test_sweep_version_hash_changes_with_any_template_change(approved) -> None:
    base = approved.sweep_version_hash
    assert sweep_version_hash(APPROVED_TEMPLATE_CATALOG) == base
    bumped = list(APPROVED_TEMPLATE_CATALOG)
    bumped[3] = dataclasses.replace(bumped[3], template_version="2")
    assert sweep_version_hash(bumped) != base
    reworded = list(APPROVED_TEMPLATE_CATALOG)
    reworded[3] = dataclasses.replace(reworded[3], text_pattern=reworded[3].text_pattern.replace("left", "remain"))
    assert sweep_version_hash(reworded) != base


def test_a_hand_built_approved_set_is_refused_by_the_sweep(approved) -> None:
    forged = ApprovedTemplateSet(
        templates=APPROVED_TEMPLATE_CATALOG,
        sweep_version_hash="forged",
        approval_record_sha256="forged",
        loader_token=None,
    )
    with pytest.raises(TypeError, match="load_approved_templates"):
        run_paraphrase_sweep([_row("r", "48+78")], forged, seed=0)


# ---------------------------------------------------------------------------------------------------------------------
# Template definition validation
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "noun_options", "operation", "message"),
    [
        ("I have 5 {first} and {second} more.", ("x",), "add", "literal digit"),
        ("I have {first} and more.", ("x",), "add", "exactly once each"),
        ("{first} and {second} and {second} again", ("x",), "add", "exactly once each"),
        ("{first} then {second} {noun}", (), "add", "no noun options"),
        ("{first} then {second} {color}", ("x",), "add", "exactly once each"),
        ("{first} then {second}", ("x",), "power", "unsupported operation"),
        ("{first} then {second} {noun}", ("3 apples",), "add", "numeric"),
    ],
)
def test_malformed_templates_are_rejected_at_construction(pattern, noun_options, operation, message) -> None:
    with pytest.raises(ValueError, match=message):
        ParaphraseTemplate("bad", "1", operation, pattern, noun_options)


def test_template_definition_hash_is_stable_and_changes_with_any_field() -> None:
    template = APPROVED_TEMPLATE_CATALOG[0]
    assert template.definition_sha256() == dataclasses.replace(template).definition_sha256()
    assert template.definition_sha256() != dataclasses.replace(template, template_version="2").definition_sha256()
    assert template.definition_sha256() != dataclasses.replace(template, noun_options=("apples",)).definition_sha256()


# ---------------------------------------------------------------------------------------------------------------------
# Sweep: paired arms, semantic guards, refusals
# ---------------------------------------------------------------------------------------------------------------------


def test_addition_row_gets_the_three_add_templates_and_four_reported_operation_refusals(approved) -> None:
    result = run_paraphrase_sweep([_row("sel-add", "48+78")], approved, seed=2)
    assert _ids(result.arms) == {"add_have_and_get", "add_two_boxes", "add_two_shelves"}
    assert len(result.arms) == 3
    assert len(result.refusals) == 4
    assert all(refusal.kind == "inapplicable" for refusal in result.refusals)
    assert all("differs from row operation" in refusal.reason for refusal in result.refusals)


def test_every_arm_keeps_the_expression_gold_answer_and_both_operands_exactly_once(approved) -> None:
    result = run_paraphrase_sweep([_row("sel-add", "48+78")], approved, seed=2)
    for arm in result.arms:
        assert arm.calc_expression == "48+78"
        assert arm.answer_text == "126"
        assert arm.paired_row_identity == "sel-add"
        assert arm.split_role == "generated_development"
        assert arm.source_split_role == "selection"
        assert arm.noun in {t.template_id: t.noun_options for t in APPROVED_TEMPLATE_CATALOG}[arm.template_id]
        assert arm.user_text.count("48") == 1 and arm.user_text.count("78") == 1


def test_rendered_text_matches_the_template_formatted_by_hand(approved) -> None:
    result = run_paraphrase_sweep([_row("sel-add", "48+78")], approved, seed=2)
    arm = next(a for a in result.arms if a.template_id == "add_have_and_get")
    expected = f"I have 48 {arm.noun} and get 78 more. How many {arm.noun} do I have now?"
    assert arm.user_text == expected


def test_subtraction_with_zero_result_is_allowed_and_negative_result_is_refused(approved) -> None:
    zero = run_paraphrase_sweep([_row("sel-zero", "5-5")], approved, seed=0)
    assert {a.template_id for a in zero.arms} == {"subtract_gave_away", "subtract_taken_out"}
    assert {a.answer_text for a in zero.arms} == {"0"}

    negative = run_paraphrase_sweep([_row("sel-neg", "5-9")], approved, seed=0)
    assert negative.arms == ()
    assert all(r.kind == "semantic_precondition" for r in negative.refusals if "negative" in r.reason)
    assert any("negative" in r.reason for r in negative.refusals)


def test_non_exact_division_is_refused_and_exact_division_gets_a_whole_share(approved) -> None:
    exact = run_paraphrase_sweep([_row("sel-div", "48/6")], approved, seed=1)
    assert _ids(exact.arms) == {"divide_equal_share"}
    (arm,) = exact.arms
    assert arm.answer_text == "8"
    assert arm.user_text.endswith("How many " + arm.noun + " does each friend get?")
    assert "48" in arm.user_text and "6 friends" in arm.user_text

    inexact = run_paraphrase_sweep([_row("sel-div2", "50/6")], approved, seed=1)
    assert inexact.arms == ()
    assert any("not exact" in r.reason for r in inexact.refusals)


def test_multiply_template_renders_second_operand_as_the_group_count(approved) -> None:
    result = run_paraphrase_sweep([_row("sel-mul", "7*4")], approved, seed=3)
    (arm,) = [a for a in result.arms if a.template_id == "multiply_groups"]
    assert arm.user_text.startswith("There are 4 bags with 7 ")
    assert arm.answer_text == "28"


def test_non_binary_expression_is_reported_for_every_template_not_silently_skipped(approved) -> None:
    result = run_paraphrase_sweep([_row("sel-unary", "-5+3")], approved, seed=0)
    assert result.arms == ()
    assert len(result.refusals) == len(APPROVED_TEMPLATE_CATALOG)
    assert all("not a single binary operation" in r.reason for r in result.refusals)


def test_same_seed_reproduces_the_same_arms_and_some_other_seed_changes_a_noun(approved) -> None:
    rows = [_row("sel-seed", "48+78")]
    assert run_paraphrase_sweep(rows, approved, seed=8) == run_paraphrase_sweep(rows, approved, seed=8)
    nouns = {
        arm.noun
        for seed in range(1, 11)
        for arm in run_paraphrase_sweep(rows, approved, seed=seed).arms
        if arm.template_id == "add_two_boxes"
    }
    assert len(nouns) > 1


def test_arm_identity_and_hash_bind_to_seed_row_and_sweep_version(approved) -> None:
    arm = run_paraphrase_sweep([_row("sel-id", "48+78")], approved, seed=4).arms[0]
    assert arm.arm_id == f"sel-id.{arm.template_id}.s4"
    assert arm.sweep_version_hash == approved.sweep_version_hash
    assert (
        arm.template_definition_sha256
        == next(t for t in APPROVED_TEMPLATE_CATALOG if t.template_id == arm.template_id).definition_sha256()
    )


def test_source_row_that_does_not_verify_fails_fast(approved) -> None:
    with pytest.raises(ValueError, match="does not verify"):
        run_paraphrase_sweep([_row("sel-bad", "5/0")], approved, seed=0)


@pytest.mark.parametrize("role", ["final_eval", "probe", "training"])
def test_protected_or_out_of_scope_role_refuses_the_whole_sweep(approved, role) -> None:
    rows = [_row("sel-ok", "48+78"), _row("bad-role", "48+78", role=role)]
    with pytest.raises(GeneratorInputRefused, match="bad-role"):
        run_paraphrase_sweep(rows, approved, seed=0)


def test_selection_row_whose_content_matches_a_synthetic_final_eval_row_is_refused(approved) -> None:
    protected_rows = [SourceRow("final-7", "Anything  ", "48+78", "final_eval")]
    fingerprints = protected_fingerprints_from_rows(protected_rows)
    with pytest.raises(GeneratorInputRefused, match="sel-copy.*protected"):
        run_paraphrase_sweep(
            [SourceRow("sel-copy", "anything", "48+78", "selection")],
            approved,
            seed=0,
            protected_fingerprints=fingerprints,
        )


def test_arm_whose_wording_reproduces_protected_content_is_refused_and_reported(approved) -> None:
    first = run_paraphrase_sweep([_row("sel-prot", "48+78")], approved, seed=5)
    target = next(a for a in first.arms if a.template_id == "add_two_boxes")
    protected = [SourceRow("final-9", target.user_text, target.calc_expression, "final_eval")]
    assert row_content_fingerprint(target.user_text, target.calc_expression) == next(
        iter(protected_fingerprints_from_rows(protected))
    )
    rerun = run_paraphrase_sweep(
        [_row("sel-prot", "48+78")],
        approved,
        seed=5,
        protected_fingerprints=protected_fingerprints_from_rows(protected),
    )
    assert target.template_id not in _ids(rerun.arms)
    assert any(r.kind == "protected_match" and r.template_id == "add_two_boxes" for r in rerun.refusals)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring hooks and paired identities
# ---------------------------------------------------------------------------------------------------------------------


def test_missing_hook_gives_null_score_and_never_zero(approved) -> None:
    arms = run_paraphrase_sweep([_row("sel-hook", "48+78")], approved, seed=0).arms
    scores = score_paraphrase_arms(arms, hooks={"add_two_boxes": lambda arm: 1.0})
    by_template = {s.template_id: s for s in scores}
    assert by_template["add_two_boxes"].score == 1.0 and by_template["add_two_boxes"].status == "scored"
    assert by_template["add_have_and_get"].score is None and by_template["add_have_and_get"].status == "no_hook"


def test_hook_returning_none_is_null_and_hook_returning_zero_is_a_real_zero(approved) -> None:
    arms = run_paraphrase_sweep([_row("sel-zero-hook", "48+78")], approved, seed=0).arms
    hooks = {"add_two_boxes": lambda arm: None, "add_have_and_get": lambda arm: 0.0}
    by_template = {s.template_id: s for s in score_paraphrase_arms(arms, hooks)}
    assert by_template["add_two_boxes"].score is None
    assert by_template["add_two_boxes"].status == "hook_returned_none"
    assert by_template["add_have_and_get"].score == 0.0
    assert by_template["add_have_and_get"].status == "scored"


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, True, "1.0"])
def test_hook_returning_nonfinite_or_non_numeric_values_fails_fast(approved, bad_value) -> None:
    arms = run_paraphrase_sweep([_row("sel-bad-hook", "48+78")], approved, seed=0).arms
    with pytest.raises(ValueError, match="non-finite or non-numeric"):
        score_paraphrase_arms(arms, hooks={"add_two_boxes": lambda arm: bad_value})


def test_paired_table_pairs_templates_on_one_row_and_marks_missing_arms_null(approved) -> None:
    rows = [_row("pair-a", "48+78"), _row("pair-b", "7*4")]
    arms = run_paraphrase_sweep(rows, approved, seed=0).arms
    scores = score_paraphrase_arms(arms, hooks={t.template_id: (lambda arm: 2.0) for t in APPROVED_TEMPLATE_CATALOG})
    table = {
        row["paired_row_identity"]: row
        for row in paired_score_table(scores, [t.template_id for t in APPROVED_TEMPLATE_CATALOG])
    }
    assert table["pair-a"]["scores"]["add_two_boxes"] == 2.0
    assert table["pair-a"]["scores"]["multiply_groups"] is None
    assert table["pair-a"]["statuses"]["multiply_groups"] == "missing_arm"
    assert table["pair-a"]["complete"] is False
    assert table["pair-b"]["scores"]["multiply_groups"] == 2.0
    assert table["pair-b"]["statuses"]["add_two_boxes"] == "missing_arm"


# ---------------------------------------------------------------------------------------------------------------------
# D037: shipped approval record, end-to-end sweep, edit-after-approval, and a reviewed hand-written fixture set
# ---------------------------------------------------------------------------------------------------------------------

SHIPPED_RECORD = (
    Path(__file__).resolve().parents[1] / "docs" / "ffn_observatory" / "specs" / "R07_template_approval.json"
)
D037_REVIEWER = "swarm-leader (delegated authority, D037, 2026-11-13)"


def test_shipped_record_approves_exactly_the_shipped_catalog() -> None:
    approved = load_approved_templates(APPROVED_TEMPLATE_CATALOG, SHIPPED_RECORD)
    assert len(approved.templates) == 7
    record = json.loads(SHIPPED_RECORD.read_text(encoding="utf-8"))
    assert {entry["template_id"] for entry in record["templates"]} == {
        template.template_id for template in APPROVED_TEMPLATE_CATALOG
    }
    for entry in record["templates"]:
        assert entry["status"] == "approved"
        assert entry["reviewer"] == D037_REVIEWER
        assert entry["decision"] == "D037"


def test_shipped_record_runs_the_sweep_end_to_end_on_synthetic_development_rows() -> None:
    approved = load_approved_templates(APPROVED_TEMPLATE_CATALOG, SHIPPED_RECORD)
    rows = [
        _row("dev-add", "48+78", role="development"),
        _row("dev-sub", "18-7", role="selection"),
        _row("dev-mul", "7*4", role="development"),
        _row("dev-div", "48/6", role="development"),
    ]
    result = run_paraphrase_sweep(rows, approved, seed=1)
    # add row -> 3 add templates, subtraction row -> 2, multiply -> 1, exact division -> 1.
    assert len(result.arms) == 7
    assert {arm.paired_row_identity for arm in result.arms} == {"dev-add", "dev-sub", "dev-mul", "dev-div"}
    assert all(arm.split_role == "generated_development" for arm in result.arms)
    assert all(refusal.kind == "inapplicable" for refusal in result.refusals)


@pytest.mark.parametrize("index", range(7))
def test_editing_any_template_field_after_approval_is_refused(tmp_path, index) -> None:
    approval = _write_approval(tmp_path / "a.json", APPROVED_TEMPLATE_CATALOG)
    original = APPROVED_TEMPLATE_CATALOG[index]
    other_operation = "add" if original.operation != "add" else "subtract"
    edits = {
        "text": dataclasses.replace(original, text_pattern=original.text_pattern + " Thanks."),
        "noun_options": dataclasses.replace(original, noun_options=original.noun_options + ("tokens",)),
        "operation": dataclasses.replace(original, operation=other_operation),
    }
    for edited_template in edits.values():
        catalog = list(APPROVED_TEMPLATE_CATALOG)
        catalog[index] = edited_template
        with pytest.raises(TemplateNotApproved, match="definition changed since approval"):
            load_approved_templates(catalog, approval)
    version_edit = list(APPROVED_TEMPLATE_CATALOG)
    version_edit[index] = dataclasses.replace(original, template_version="2")
    with pytest.raises(TemplateNotApproved, match="approved version differs"):
        load_approved_templates(version_edit, approval)


# Reviewed fixture set (D037). Expected texts and golds were written by hand from the operands, the intended
# operation and the template wording. {noun} is the only slot the seed may choose; the test checks the noun is one
# of the template's approved nouns and that the rest of the sentence matches exactly.
REVIEWED_FIXTURES = (
    # template_id, row expression, expected text with {noun}, hand-computed gold
    ("add_have_and_get", "48+78", "I have 48 {noun} and get 78 more. How many {noun} do I have now?", "126"),
    (
        "add_two_boxes",
        "48+78",
        "There are 48 {noun} in one box and 78 {noun} in another box. How many {noun} are there in total?",
        "126",
    ),
    (
        "add_two_shelves",
        "48+78",
        "A shop has 48 {noun} on one shelf and 78 {noun} on another shelf. What is the total number of {noun}?",
        "126",
    ),
    ("subtract_gave_away", "18-7", "I had 18 {noun} and gave away 7. How many {noun} are left?", "11"),
    ("subtract_taken_out", "18-7", "A basket holds 18 {noun}. After 7 {noun} are taken out, how many remain?", "11"),
    (
        "multiply_groups",
        "7*4",
        "There are 4 bags with 7 {noun} in each bag. How many {noun} are there altogether?",
        "28",
    ),
    (
        "divide_equal_share",
        "48/6",
        "48 {noun} are shared equally among 6 friends. How many {noun} does each friend get?",
        "8",
    ),
)


def test_reviewed_fixture_set_covers_every_approved_template() -> None:
    assert {fixture[0] for fixture in REVIEWED_FIXTURES} == {t.template_id for t in APPROVED_TEMPLATE_CATALOG}


def test_every_approved_template_renders_its_reviewed_text_and_gold() -> None:
    approved = load_approved_templates(APPROVED_TEMPLATE_CATALOG, SHIPPED_RECORD)
    rows = [_row("fx-add", "48+78"), _row("fx-sub", "18-7"), _row("fx-mul", "7*4"), _row("fx-div", "48/6")]
    arms_by_key = {
        (arm.paired_row_identity, arm.template_id, seed): arm
        for seed in (1, 2, 3)
        for arm in run_paraphrase_sweep(rows, approved, seed=seed).arms
    }
    row_for_expression = {"48+78": "fx-add", "18-7": "fx-sub", "7*4": "fx-mul", "48/6": "fx-div"}
    nouns_by_template = {t.template_id: t.noun_options for t in APPROVED_TEMPLATE_CATALOG}
    for template_id, expression, expected_pattern, expected_gold in REVIEWED_FIXTURES:
        for seed in (1, 2, 3):
            arm = run_paraphrase_sweep(rows, approved, seed=seed)
            matching = [a for a in arm.arms if a.template_id == template_id]
            assert len(matching) == 1, (template_id, seed)
            (arm,) = matching
            assert arm.noun in nouns_by_template[template_id]
            assert arm.user_text == expected_pattern.format(noun=arm.noun), template_id
            assert arm.answer_text == expected_gold, template_id
            assert arm.calc_expression == expression
            assert arm.paired_row_identity == row_for_expression[expression]
    assert len(arms_by_key) == 3 * 7


@pytest.mark.parametrize(
    ("expression", "operation_refused_reason"),
    [("18-25", "negative"), ("50/6", "not exact")],
)
def test_subtraction_with_second_above_first_and_inexact_division_produce_no_arms(
    expression, operation_refused_reason
) -> None:
    approved = load_approved_templates(APPROVED_TEMPLATE_CATALOG, SHIPPED_RECORD)
    result = run_paraphrase_sweep([_row("guard-row", expression)], approved, seed=0)
    assert result.arms == ()
    assert any(operation_refused_reason in refusal.reason for refusal in result.refusals)
