"""Agent-loop hygiene tools: acceptance tests (written before the implementation).

Covers five research tools under tools/ffn_observatory/research/:
  F88  evaluator_fuzzer      bounded fuzzing of the <calc> evaluator against an independent oracle
  F98  experiment_dag        structured-metadata DAG: cycles, missing prerequisites, stale evidence
  F101 prediction_scoreboard committed predicted ranges vs observed values; misses are kept
  F109 claim_checker         "N/M" and "N rows" claims in a plan document checked against linked results
  O50  explain               bounded text for one saved record; never runs a model

All numbers these tools print are labelled [host]. Tests are CPU-only and fast.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from reference.stage3_calc_evaluator import CalcSyntaxError, evaluate_expression
from tools.ffn_observatory.research.claim_checker import audit_all_numbers, check_claims_in_document
from tools.ffn_observatory.research.evaluator_fuzzer import (
    compare_candidate_with_oracle,
    grammar_is_valid,
    oracle_outcome,
    run_fuzz_campaign,
)
from tools.ffn_observatory.research.experiment_dag import build_experiment_dag
from tools.ffn_observatory.research.explain import explain_record
from tools.ffn_observatory.research.prediction_scoreboard import build_prediction_scoreboard, load_experiment_scoreboard

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_SOURCE_PATH = REPOSITORY_ROOT / "reference" / "stage3_calc_evaluator.py"


# ---------------------------------------------------------------------------
# F88 evaluator fuzzer
# ---------------------------------------------------------------------------


def _load_copy_of_evaluator(directory: Path, mutated_source: str):
    """Write a mutated copy of the evaluator into a scratch directory and import it."""
    copy_path = directory / "stage3_calc_evaluator_copy.py"
    copy_path.write_text(mutated_source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("stage3_calc_evaluator_copy", copy_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_with_one_replacement(old: str, new: str) -> str:
    source = EVALUATOR_SOURCE_PATH.read_text(encoding="utf-8")
    assert source.count(old) == 1, f"planted-fault anchor must occur exactly once: {old!r}"
    return source.replace(old, new)


TRAILING_WHITESPACE_NORMALIZATION = "trailing ASCII whitespace is ignored between completed grammar tokens"


def test_reference_evaluator_matches_declared_trailing_whitespace_normalization() -> None:
    report = run_fuzz_campaign(evaluate_expression, seed=1, max_cases=1500, max_expression_depth=4, max_seconds=60.0)
    assert report.cases_run == 1500
    assert report.stopped_reason == "case_limit"
    assert report.counterexamples == ()
    assert compare_candidate_with_oracle(evaluate_expression, "0 ") is None
    assert compare_candidate_with_oracle(evaluate_expression, "1 + 2\t") is None
    with pytest.raises(CalcSyntaxError):  # explicit fuzzer normalization handles this legacy tokenizer divergence
        evaluate_expression("0 ")


def test_reference_evaluator_has_no_known_divergence() -> None:
    report = run_fuzz_campaign(evaluate_expression, seed=1, max_cases=1500, max_expression_depth=4, max_seconds=60.0)
    assert report.counterexamples == ()
    assert report.maximum_generated_depth <= 4


def test_oracle_gives_exact_value_with_c_truncating_division() -> None:
    assert oracle_outcome("-7 / 2") == ("value", -3)
    assert oracle_outcome("-7 % 2") == ("value", -1)
    assert oracle_outcome("7 / -2") == ("value", -3)


def test_oracle_marks_intermediate_out_of_range_as_range() -> None:
    assert oracle_outcome("8388607 + 1") == ("range", None)
    assert oracle_outcome("12 / 0") == ("range", None)


def test_negative_minimum_literal_is_a_value_not_a_range_error() -> None:
    assert oracle_outcome("-8388608") == ("value", -8388608)
    assert compare_candidate_with_oracle(evaluate_expression, "-8388608") is None


def test_range_error_seen_before_later_syntax_error_is_not_a_mismatch() -> None:
    # The evaluator raises CalcRangeError while parsing, before it reaches the unmatched ')'.
    assert grammar_is_valid("9999999*9999999 )") is False
    assert oracle_outcome("9999999*9999999 )")[0] == "syntax_or_range"
    assert compare_candidate_with_oracle(evaluate_expression, "9999999*9999999 )") is None


def test_grammar_only_oracle_matches_evaluator_syntax_acceptance() -> None:
    for valid_expression in ["3 + 4", "(1)", "-(2)", "--5", "1 % 2 * 3"]:
        assert grammar_is_valid(valid_expression) is True
    for invalid_expression in ["3 + * 4", "(1", "1 2", "", "   ", "x"]:
        assert grammar_is_valid(invalid_expression) is False


def test_planted_division_sign_fault_is_detected_and_shrunk(tmp_path: Path) -> None:
    mutated = _source_with_one_replacement(
        "if (value < 0) != (right < 0):",
        "if False:",
    )
    candidate = _load_copy_of_evaluator(tmp_path, mutated).evaluate_expression
    report = run_fuzz_campaign(candidate, seed=7, max_cases=3000, max_expression_depth=4, max_seconds=60.0)
    assert report.counterexamples, "planted division fault was not detected"
    shortest = min(report.counterexamples, key=lambda found: len(found.shrunk_expression))
    assert len(shortest.shrunk_expression) <= 6
    assert compare_candidate_with_oracle(candidate, shortest.shrunk_expression) is not None


def test_planted_minimum_boundary_fault_is_detected_directly(tmp_path: Path) -> None:
    mutated = _source_with_one_replacement(
        "if not SIGNED_24_MINIMUM <= value <= SIGNED_24_MAXIMUM:",
        "if not SIGNED_24_MINIMUM < value <= SIGNED_24_MAXIMUM:",
    )
    candidate = _load_copy_of_evaluator(tmp_path, mutated).evaluate_expression
    assert compare_candidate_with_oracle(candidate, "-8388608") is not None


def test_counterexamples_are_persisted_to_directory(tmp_path: Path) -> None:
    mutated = _source_with_one_replacement("if (value < 0) != (right < 0):", "if False:")
    candidate = _load_copy_of_evaluator(tmp_path, mutated).evaluate_expression
    persist_directory = tmp_path / "counterexamples"
    report = run_fuzz_campaign(
        candidate,
        seed=7,
        max_cases=3000,
        max_expression_depth=4,
        max_seconds=60.0,
        counterexample_directory=persist_directory,
    )
    saved_files = sorted(persist_directory.glob("counterexample_*.json"))
    assert len(saved_files) == len(report.counterexamples) > 0
    saved = json.loads(saved_files[0].read_text(encoding="utf-8"))
    assert {"expression", "shrunk_expression", "mismatch_kind", "oracle_category"} <= set(saved)


def test_time_limit_stops_the_campaign_before_any_case() -> None:
    report = run_fuzz_campaign(evaluate_expression, seed=3, max_cases=10_000, max_expression_depth=4, max_seconds=0.0)
    assert report.stopped_reason == "time_limit"
    assert report.cases_run == 0


def test_expression_length_bound_is_respected() -> None:
    report = run_fuzz_campaign(
        evaluate_expression,
        seed=5,
        max_cases=400,
        max_expression_depth=3,
        max_expression_characters=40,
        max_seconds=30.0,
    )
    assert 0 < report.longest_expression_characters <= 40
    assert report.cases_run == 400


# ---------------------------------------------------------------------------
# F98 experiment DAG
# ---------------------------------------------------------------------------


def _write_experiment(
    repository_root: Path,
    experiment_folder_name: str,
    metadata: dict | None,
    prose: str = "Prose only.\n",
) -> Path:
    folder = repository_root / "experiments" / experiment_folder_name
    folder.mkdir(parents=True, exist_ok=True)
    body = prose
    if metadata is not None:
        body += "\n```json\n" + json.dumps({"experiment_metadata": metadata}, indent=2) + "\n```\n"
    (folder / "hypothesis.md").write_text(body, encoding="utf-8")
    return folder


def _metadata(experiment_id: str, prerequisites: list[str], evidence: list[dict] | None = None) -> dict:
    return {
        "experiment_id": experiment_id,
        "status": "complete",
        "prerequisites": prerequisites,
        "evidence": evidence or [],
    }


def test_cycle_between_experiments_is_flagged(tmp_path: Path) -> None:
    _write_experiment(tmp_path, "E001_alpha", _metadata("E001", ["E002"]))
    _write_experiment(tmp_path, "E002_beta", _metadata("E002", ["E001"]))
    dag = build_experiment_dag(tmp_path)
    cycle_flags = [flag for flag in dag["flags"] if flag["kind"] == "cycle"]
    assert len(cycle_flags) == 1
    assert set(cycle_flags[0]["experiment_ids"]) == {"E001", "E002"}


def test_missing_prerequisite_is_flagged(tmp_path: Path) -> None:
    _write_experiment(tmp_path, "E001_alpha", _metadata("E001", ["E999"]))
    dag = build_experiment_dag(tmp_path)
    flags = [flag for flag in dag["flags"] if flag["kind"] == "missing_prerequisite"]
    assert flags == [{"kind": "missing_prerequisite", "experiment_id": "E001", "prerequisite_id": "E999"}]


def test_stale_and_missing_evidence_are_flagged(tmp_path: Path) -> None:
    evidence_path = tmp_path / "experiments" / "E001_alpha" / "results.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text('{"value": 2}', encoding="utf-8")
    _write_experiment(
        tmp_path,
        "E001_alpha",
        _metadata(
            "E001",
            [],
            evidence=[
                {"path": "experiments/E001_alpha/results.json", "sha256": "0" * 64},
                {"path": "experiments/E001_alpha/missing.csv", "sha256": "1" * 64},
            ],
        ),
    )
    dag = build_experiment_dag(tmp_path)
    kinds = sorted(flag["kind"] for flag in dag["flags"])
    assert kinds == ["missing_evidence", "stale_evidence"]


def test_prose_dependencies_are_not_inferred(tmp_path: Path) -> None:
    _write_experiment(tmp_path, "E001_alpha", None, prose="This depends on E002 and E003.\n")
    _write_experiment(tmp_path, "E002_beta", _metadata("E002", []))
    dag = build_experiment_dag(tmp_path)
    assert dag["edges"] == []
    assert {"kind": "missing_metadata", "experiment_folder": "E001_alpha"} in dag["flags"]


def test_malformed_metadata_block_fails_fast(tmp_path: Path) -> None:
    folder = tmp_path / "experiments" / "E001_alpha"
    folder.mkdir(parents=True)
    (folder / "hypothesis.md").write_text("```json\n{not valid json\n```\n", encoding="utf-8")
    with pytest.raises(ValueError, match="E001_alpha"):
        build_experiment_dag(tmp_path)


def test_dag_exposes_blocked_by_and_structured_gate_results(tmp_path: Path) -> None:
    _write_experiment(tmp_path, "E001", _metadata("E001", []))
    _write_experiment(tmp_path, "E002", _metadata("E002", ["E001"]))
    result_folder = tmp_path / "experiments" / "E002"
    (result_folder / "results.json").write_text(
        json.dumps({"gates": [{"name": "selection", "status": "fail"}]}), encoding="utf-8"
    )
    dag = build_experiment_dag(tmp_path)
    assert dag["nodes"][1]["blocked_by"] == ["E001"]
    assert dag["gates"][0]["gate"]["status"] == "fail"


# ---------------------------------------------------------------------------
# F101 prediction scoreboard
# ---------------------------------------------------------------------------


def _prediction(prediction_id: str, experiment_id: str, low: float, high: float, probability: float | None = None):
    row = {
        "prediction_id": prediction_id,
        "experiment_id": experiment_id,
        "metric": "cycles_per_token",
        "predicted_low": low,
        "predicted_high": high,
        "committed_commit": "abc1234",
    }
    if probability is not None:
        row["predicted_probability"] = probability
    return row


def test_a_miss_is_kept_in_the_scoreboard_not_dropped() -> None:
    predictions = [
        _prediction("P1", "E010", 10.0, 20.0),
        _prediction("P2", "E011", 10.0, 20.0),
        _prediction("P3", "E012", 10.0, 20.0),
        _prediction("P4", "E013", 10.0, 20.0),
    ]
    observations = {
        "E010": {"status": "complete", "metrics": {"cycles_per_token": 15.0}},
        "E011": {"status": "complete", "metrics": {"cycles_per_token": 25.0}},
        "E012": {"status": "failed"},
        "E013": {"status": "inconclusive", "inconclusive_reason": "thermal throttling"},
    }
    scoreboard = build_prediction_scoreboard(predictions, observations)
    assert [row["prediction_id"] for row in scoreboard["rows"]] == ["P1", "P2", "P3", "P4"]
    statuses = {row["prediction_id"]: row["status"] for row in scoreboard["rows"]}
    assert statuses == {"P1": "hit", "P2": "miss", "P3": "failed_experiment", "P4": "inconclusive"}
    assert scoreboard["summary"]["hit_rate"] == 0.5


def test_calibration_is_reported_only_when_probabilities_exist() -> None:
    observations = {"E010": {"status": "complete", "metrics": {"cycles_per_token": 15.0}}}
    without = build_prediction_scoreboard([_prediction("P1", "E010", 10.0, 20.0)], observations)
    assert without["calibration"] == {"status": "no_probabilities", "brier_score": None}
    with_probability = build_prediction_scoreboard(
        [_prediction("P1", "E010", 10.0, 20.0, probability=0.8)],
        observations,
    )
    assert with_probability["calibration"]["status"] == "computed"
    assert with_probability["calibration"]["brier_score"] == pytest.approx((0.8 - 1.0) ** 2)


def test_inverted_predicted_range_fails_fast() -> None:
    with pytest.raises(ValueError, match="predicted_low"):
        build_prediction_scoreboard([_prediction("P1", "E010", 20.0, 10.0)], {})


def _git_fixture_run(root: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "commit.gpgsign=false", *arguments],
        check=True, capture_output=True,
    )


def test_scoreboard_loads_prediction_and_actual_from_experiment_files(tmp_path: Path) -> None:
    # R101: the prediction must be committed before its results exist, otherwise it is unverified.
    _git_fixture_run(tmp_path, "init", "-q", "-b", "main")
    folder = tmp_path / "experiments" / "E777_fixture"
    folder.mkdir(parents=True)
    (folder / "hypothesis.md").write_text("[mine] Prediction: gain 5 to 12 rows.\n", encoding="utf-8")
    _git_fixture_run(tmp_path, "add", "experiments/E777_fixture/hypothesis.md")
    _git_fixture_run(tmp_path, "commit", "-q", "-m", "E777: hypothesis")
    (folder / "results.csv").write_text("metric,value\nrows,8\n", encoding="utf-8")
    _git_fixture_run(tmp_path, "add", "experiments/E777_fixture/results.csv")
    _git_fixture_run(tmp_path, "commit", "-q", "-m", "E777: results")
    scoreboard = load_experiment_scoreboard(tmp_path)
    assert scoreboard["rows"][0]["status"] == "hit"
    assert scoreboard["rows"][0]["observed_value"] == 8


def test_scoreboard_refuses_to_count_an_uncommitted_prediction_outside_git(tmp_path: Path) -> None:
    folder = tmp_path / "experiments" / "E777_fixture"
    folder.mkdir(parents=True)
    (folder / "hypothesis.md").write_text("[mine] Prediction: gain 5 to 12 rows.\n", encoding="utf-8")
    (folder / "results.csv").write_text("metric,value\nrows,8\n", encoding="utf-8")
    scoreboard = load_experiment_scoreboard(tmp_path)
    assert scoreboard["rows"][0]["status"] == "unverified_commitment"
    assert scoreboard["rows"][0]["observed_value"] is None
    assert scoreboard["summary"]["hit_rate"] is None


# ---------------------------------------------------------------------------
# F109 claim checker
# ---------------------------------------------------------------------------


def _write_csv(path: Path, data_rows: int) -> None:
    lines = ["prompt_id,passed"] + [f"{index},1" for index in range(data_rows)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_seeded_wrong_denominator_is_flagged(tmp_path: Path) -> None:
    _write_csv(tmp_path / "results" / "gate.csv", data_rows=18)
    plan = tmp_path / "plan.md"
    plan.write_text("The gate passed 17/20 prompts (see `results/gate.csv`).\n", encoding="utf-8")
    claims = check_claims_in_document(plan, tmp_path)
    assert len(claims) == 1
    assert claims[0]["status"] == "wrong_denominator"
    assert claims[0]["file_row_count"] == 18


def test_correct_fraction_and_row_claims_are_verified(tmp_path: Path) -> None:
    _write_csv(tmp_path / "results" / "gate.csv", data_rows=18)
    plan = tmp_path / "plan.md"
    plan.write_text(
        "All 18/18 prompts ran (`results/gate.csv`).\nThe file has 18 rows (`results/gate.csv`).\n",
        encoding="utf-8",
    )
    statuses = [claim["status"] for claim in check_claims_in_document(plan, tmp_path)]
    assert statuses == ["verified", "verified"]


def test_unlinked_claim_is_reported_unlinked(tmp_path: Path) -> None:
    plan = tmp_path / "plan.md"
    plan.write_text("We measured 9 rows of traces.\n", encoding="utf-8")
    claims = check_claims_in_document(plan, tmp_path)
    assert [claim["status"] for claim in claims] == ["unlinked"]


def test_link_to_missing_file_is_reported_unlinked(tmp_path: Path) -> None:
    plan = tmp_path / "plan.md"
    plan.write_text("Passed 3/4 (`results/absent.csv`).\n", encoding="utf-8")
    claims = check_claims_in_document(plan, tmp_path)
    assert [claim["status"] for claim in claims] == ["unlinked"]


def test_dates_and_paths_are_not_read_as_claims(tmp_path: Path) -> None:
    plan = tmp_path / "plan.md"
    plan.write_text("Written 2026/11/12 under experiments/E041/results.csv.\n", encoding="utf-8")
    assert check_claims_in_document(plan, tmp_path) == []


def test_unified_plan_tagged_number_audit_lists_unlinked_values(tmp_path: Path) -> None:
    (tmp_path / "experiments" / "E1").mkdir(parents=True)
    (tmp_path / "experiments" / "E1" / "results.md").write_text("Measured 5/10 [host].\n", encoding="utf-8")
    plan = tmp_path / "plan.md"
    plan.write_text(
        "Gain of 5/12 rows [mine], no results yet.\nObserved 5/10 [host] (`experiments/E1/results.md`).\n",
        encoding="utf-8",
    )
    audit = audit_all_numbers(plan, tmp_path)
    assert audit
    assert any(item["status"] == "unlinked" for item in audit)


def test_unlabeled_design_numbers_are_not_claims(tmp_path: Path) -> None:
    plan = tmp_path / "plan.md"
    plan.write_text("KL budget = ln 2 [mine]\n", encoding="utf-8")
    assert audit_all_numbers(plan, tmp_path) == []


# ---------------------------------------------------------------------------
# O50 explain
# ---------------------------------------------------------------------------


def _write_records(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_explain_output_respects_size_limit(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    _write_records(
        records_path,
        [
            {
                "row_id": "r1",
                "prompt": "p" * 10_000,
                "gold": "12 / 4",
                "output": "o" * 10_000,
                "verdict": "fail",
                "class": "operator_direction",
            }
        ],
    )
    text = explain_record(records_path, "r1", max_characters=400)
    assert len(text) <= 400
    assert "truncated" in text


def test_explain_names_missing_fields(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    _write_records(records_path, [{"row_id": "r2", "prompt": "3 + 4", "output": "7", "verdict": "pass"}])
    text = explain_record(records_path, "r2")
    assert "[missing: gold]" in text
    assert "[missing: class]" in text
    assert "prompt: 3 + 4" in text


def test_explain_unknown_row_fails_fast(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    _write_records(records_path, [{"row_id": "r1"}])
    with pytest.raises(ValueError, match="r404"):
        explain_record(records_path, "r404")


def test_explain_rejects_limit_too_small_to_hold_its_own_marker(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    _write_records(records_path, [{"row_id": "r1"}])
    with pytest.raises(ValueError, match="max_characters"):
        explain_record(records_path, "r1", max_characters=10)


def test_explain_imports_only_standard_library_and_no_model_code() -> None:
    module_path = REPOSITORY_ROOT / "tools" / "ffn_observatory" / "research" / "explain.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            imported_roots.add(node.module.split(".")[0])
    allowed = {"__future__", "argparse", "json", "pathlib", "sys", "typing"}
    assert imported_roots <= allowed, f"unexpected imports: {sorted(imported_roots - allowed)}"
