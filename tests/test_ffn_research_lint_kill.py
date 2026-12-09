import builtins
import math

import pytest

from tools.ffn_observatory.research.kill_criteria import evaluate_criterion, validate_criterion
from tools.ffn_observatory.research.provenance_linter import lint_experiment_spec


def criterion(kind="kill", op="<=", threshold=3):
    return {"version": 1, "kind": kind, "predicate": {"metric": "loss", "op": op, "threshold": threshold, "unit": "nats"}}


def test_kill_predicate_exact_boundary_triggers_kill_and_adjacent_value_continues():
    at_boundary = evaluate_criterion(criterion(), {"loss": {"value": 3, "unit": "nats"}})
    above_boundary = evaluate_criterion(criterion(), {"loss": {"value": 3.0001, "unit": "nats"}})
    assert (at_boundary["status"], at_boundary["action"]) == ("pass", "kill")
    assert (above_boundary["status"], above_boundary["action"]) == ("fail", "continue")


@pytest.mark.parametrize("kind", ["kill", "accept", "stop"])
def test_criterion_kind_controls_action_without_changing_predicate(kind):
    result = evaluate_criterion(criterion(kind=kind), {"loss": {"value": 2, "unit": "nats"}})
    assert result["status"] == "pass"
    assert result["action"] == kind


def test_missing_metric_is_unknown_while_real_zero_is_a_finite_value():
    missing = evaluate_criterion(criterion(op=">", threshold=0), {})
    zero = evaluate_criterion(criterion(op="==", threshold=0), {"loss": {"value": 0, "unit": "nats"}})
    assert (missing["status"], missing["action"]) == ("unknown", "unknown")
    assert (zero["status"], zero["observed"]) == ("pass", 0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_metric_is_unknown(value):
    result = evaluate_criterion(criterion(), {"loss": {"value": value, "unit": "nats"}})
    assert (result["status"], result["reason"]) == ("unknown", "metric_nonfinite")


def test_unit_mismatch_is_an_error_instead_of_a_comparison():
    with pytest.raises(ValueError, match="does not match"):
        evaluate_criterion(criterion(), {"loss": {"value": 2, "unit": "seconds"}})


@pytest.mark.parametrize("payload", [
    "__import__('os').system('touch /tmp/pwned')",
    "(lambda: 1)()",
    {"version": 1, "kind": "kill", "predicate": {"metric": "x", "op": "==", "threshold": "__import__('os')", "unit": "u"}},
])
def test_code_shaped_or_stringified_expressions_are_rejected_without_execution(monkeypatch, payload):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("dynamic Python execution must never be called")

    monkeypatch.setattr(builtins, "eval", forbidden)
    monkeypatch.setattr(builtins, "exec", forbidden)
    with pytest.raises((TypeError, ValueError)):
        validate_criterion(payload)


def test_linter_flags_missing_tags_references_and_dangling_evidence(tmp_path):
    (tmp_path / "existing.json").write_text("{}", encoding="utf-8")
    spec = {
        "prediction": "loss should stay under 3 nats",
        "kill_criterion": criterion(),
        "claims": [
            {"text": "published result", "tag": "paper", "references": [], "evidence": []},
            {"text": "our measured outcome", "tag": "mine", "references": [], "evidence": ["missing.csv"]},
            {"text": "untagged assertion", "evidence": []},
            {"text": "planned claim", "tag": "mine", "status": "proposed"},
        ],
    }
    report = lint_experiment_spec(spec, evidence_root=tmp_path)
    codes = {issue["code"] for issue in report["issues"]}
    assert not report["valid"] and report["block_real_spec"]
    assert {"missing_reference", "dangling_evidence", "missing_or_invalid_provenance_tag"} <= codes


def test_linter_accepts_well_sourced_and_explicitly_proposed_claims(tmp_path):
    (tmp_path / "result.json").write_text('{"value": 1}\n', encoding="utf-8")
    spec = {
        "prediction": {"metric": "loss", "low": 1, "high": 2, "unit": "nats"},
        "kill_criterion": criterion(),
        "claims": [
            {"text": "paper finding", "tag": "paper", "references": ["doi:10/example"]},
            {"text": "observed here", "tag": "mine", "evidence": ["result.json"]},
            {"text": "planned claim", "tag": "mine", "status": "proposed"},
            {"text": "version two finding", "tag": "v2", "references": ["report:v2#claim-2"]},
        ],
    }
    report = lint_experiment_spec(spec, evidence_root=tmp_path)
    assert report["valid"] and not report["issues"]


def test_linter_missing_fields_and_malformed_criterion_block_real_spec():
    report = lint_experiment_spec({"prediction": "expected value", "kill_criterion": "loss < 2"})
    codes = {issue["code"] for issue in report["issues"]}
    assert {"missing_required_field", "invalid_kill_criterion"} <= codes
    assert report["block_real_spec"]
