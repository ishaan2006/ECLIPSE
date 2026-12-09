"""Wave 2 research tools: E042 remaining tools (O38, F87, F125), E043 (O39), and F89 to F93 [host].

Acceptance tests, written before the implementation. CPU-only, tiny random torch modules, fake trainers.
No model is loaded, no training runs, and no eval rows are read. Spec: docs/architecture/FFN_OBSERVATORY.md R38,
R39, R87, R89 to R93, R125.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

import pytest
import torch
from torch import nn

from reference.stage3_calc_evaluator import evaluate_expression
from tools.ffn_observatory.research import branch_alignment as alignment
from tools.ffn_observatory.research import branch_tree as tree
from tools.ffn_observatory.research import dream_generator as dreams
from tools.ffn_observatory.research import dream_trial as trials
from tools.ffn_observatory.research import layer_lr_tiers as tiers
from tools.ffn_observatory.research import quadratic_mixture_fit as quadratic
from tools.ffn_observatory.research import recipe_archive as archive
from tools.ffn_observatory.research import soup
from tools.ffn_observatory.research import teacher_browser as browser

torch.set_num_threads(1)


# ----------------------------------------------------------------------------------------------------------------------
# O38 verified dream generator
# ----------------------------------------------------------------------------------------------------------------------


def _candidate(prompt: str, expression: str, answer: str, bucket: str = "b1") -> dict:
    return {"prompt": prompt, "expression": expression, "claimed_answer": answer, "bucket": bucket,
            "provenance": "unit-test-generator"}


def test_every_emitted_dream_answer_verifies_against_the_evaluator() -> None:
    candidates = [
        _candidate("what is 12 plus 30", "12 + 30", "42"),
        _candidate("what is 7 divided by 2", "7 / 2", "3"),
        _candidate("what is minus 9 times 4", "0 - 9 * 4", "-36"),
    ]
    batch = dreams.generate_verified_dream_rows(candidates, held_out_expressions=set())
    assert len(batch.accepted_rows) == 3
    for row in batch.accepted_rows:
        assert str(evaluate_expression(row["expression"])) == row["answer"]


def test_wrong_claimed_answer_is_rejected_not_emitted() -> None:
    batch = dreams.generate_verified_dream_rows([_candidate("p", "2 + 3", "6")], held_out_expressions=set())
    assert batch.accepted_rows == []
    assert [reason for _, reason in batch.rejected] == ["answer_mismatch"]


def test_evaluator_error_and_overflow_are_rejected() -> None:
    candidates = [
        _candidate("divide by zero", "1 / 0", "ERR"),
        _candidate("overflow", "8000000 * 2", "16000000"),
    ]
    batch = dreams.generate_verified_dream_rows(candidates, held_out_expressions=set())
    assert batch.accepted_rows == []
    assert [reason for _, reason in batch.rejected] == ["evaluator_error", "evaluator_error"]


def test_duplicates_and_held_out_leaks_are_reported_and_leaks_rejected() -> None:
    candidates = [
        _candidate("p1", "2 + 2", "4"),
        _candidate("p1 again", "2 + 2", "4"),
        _candidate("leaked", "5 + 5", "10"),
    ]
    batch = dreams.generate_verified_dream_rows(candidates, held_out_expressions={"5 + 5"})
    assert [row["expression"] for row in batch.accepted_rows] == ["2 + 2"]
    assert batch.duplicate_count == 1
    assert [reason for _, reason in batch.rejected] == ["duplicate", "held_out_leak"]


def test_replay_quota_is_seventy_percent_rounded_up() -> None:
    assert dreams.replay_quota_required(1) == 1
    assert dreams.replay_quota_required(3) == 3
    assert dreams.replay_quota_required(10) == 7
    assert dreams.replay_quota_required(11) == 8


def test_batch_below_replay_quota_is_rejected() -> None:
    sources = ["replay"] * 6 + ["failure_bucket"] * 4  # 6 of 10 replay, quota is 7
    with pytest.raises(dreams.ReplayQuotaViolation):
        dreams.check_replay_quota(sources)


def test_batch_meeting_replay_quota_is_accepted() -> None:
    dreams.check_replay_quota(["replay"] * 7 + ["failure_bucket"] * 3)


def test_small_batch_below_quota_is_rejected_and_all_replay_is_accepted() -> None:
    with pytest.raises(dreams.ReplayQuotaViolation):
        dreams.check_replay_quota(["replay", "failure_bucket"])
    dreams.check_replay_quota(["replay"])


def test_unknown_batch_source_label_is_refused() -> None:
    with pytest.raises(ValueError):
        dreams.check_replay_quota(["replay", "mystery"])


# ----------------------------------------------------------------------------------------------------------------------
# F87 dream trial runner
# ----------------------------------------------------------------------------------------------------------------------


class _FakeState:
    """A tiny incumbent: one weight tensor and one buffer. The fake trainer changes only the copy it receives."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        self.weights = {"layer.weight": torch.randn(3, 2), "layer.bias": torch.zeros(3)}


def _make_trainer(effects: dict[str, float], failing: set[str] = frozenset(), seen_initial: list | None = None):
    """Returns a trainer whose result improves the selection loss by effects[batch_id]. Records iterations used."""

    def train(state: dict, batch: trials.CandidateBatch, *, iterations: int) -> dict:
        assert iterations == trials.TRIAL_ITERATIONS
        if seen_initial is not None:
            seen_initial.append(trials.state_fingerprint(state))
        if batch.batch_id in failing:
            raise RuntimeError("simulated trainer failure")
        for value in state.values():
            value.add_(1.0)  # mutate the copy in place, as a real optimizer would
        return {"effect": effects[batch.batch_id]}

    return train


def _selection_loss(state: dict) -> float:
    # Incumbent (no "effect" key) scores 10.0. A trained copy scores 10 minus its recorded effect, so a bigger effect
    # is a bigger improvement.
    return 10.0 - state["effect"] if "effect" in state else 10.0


def _candidate_batches(count: int) -> list[trials.CandidateBatch]:
    return [
        trials.CandidateBatch(batch_id=f"cand_{index:02d}", row_ids=(index,), row_sources=("replay",))
        for index in range(count)
    ]


def test_trial_runner_rejects_candidate_batches_below_replay_quota_before_training() -> None:
    called = False

    def trainer(state: dict, batch: trials.CandidateBatch, *, iterations: int) -> dict:
        nonlocal called
        called = True
        return state

    invalid = trials.CandidateBatch(
        batch_id="bad-replay", row_ids=(1, 2), row_sources=("replay", "failure_bucket")
    )
    with pytest.raises(dreams.ReplayQuotaViolation):
        trials.run_dream_trials(
            _FakeState().weights,
            [invalid],
            train_function=trainer,
            selection_loss_function=_selection_loss,
        )
    assert called is False


def test_keep_count_is_ceil_thirty_percent_with_minimum_one() -> None:
    assert trials.keep_count(0) == 0
    assert trials.keep_count(1) == 1
    assert trials.keep_count(4) == 2  # ceil(1.2)
    assert trials.keep_count(10) == 3
    assert trials.keep_count(11) == 4  # ceil(3.3)


def test_top_thirty_percent_by_improvement_is_selected() -> None:
    effects = {f"cand_{index:02d}": float(index) for index in range(10)}  # cand_09 is the biggest win
    report = trials.run_dream_trials(
        _FakeState().weights, _candidate_batches(10),
        train_function=_make_trainer(effects), selection_loss_function=_selection_loss,
    )
    assert report.selected_batch_ids == ["cand_09", "cand_08", "cand_07"]
    assert report.ranking[0] == "cand_09"


def test_selection_and_ranking_are_reproducible_regardless_of_input_order() -> None:
    effects = {"cand_00": 2.0, "cand_01": 2.0, "cand_02": 5.0, "cand_03": 1.0}  # tie between 00 and 01
    batches = _candidate_batches(4)
    first = trials.run_dream_trials(_FakeState().weights, batches,
                                    train_function=_make_trainer(effects), selection_loss_function=_selection_loss)
    second = trials.run_dream_trials(_FakeState().weights, list(reversed(batches)),
                                     train_function=_make_trainer(effects), selection_loss_function=_selection_loss)
    assert first.selected_batch_ids == second.selected_batch_ids == ["cand_02", "cand_00"]
    assert first.ranking == second.ranking


def test_trials_start_from_identical_incumbent_and_incumbent_is_unchanged() -> None:
    state = _FakeState().weights
    before = trials.state_fingerprint(state)
    initial_states: list[str] = []
    effects = {f"cand_{index:02d}": float(index) for index in range(3)}
    trials.run_dream_trials(state, _candidate_batches(3),
                            train_function=_make_trainer(effects, seen_initial=initial_states),
                            selection_loss_function=_selection_loss)
    assert len(set(initial_states)) == 1
    assert initial_states[0] == before
    assert trials.state_fingerprint(state) == before


def test_failed_trial_is_recorded_and_never_selected() -> None:
    effects = {f"cand_{index:02d}": 1.0 for index in range(3)}
    effects["cand_02"] = 100.0
    report = trials.run_dream_trials(
        _FakeState().weights, _candidate_batches(3),
        train_function=_make_trainer(effects, failing={"cand_02"}), selection_loss_function=_selection_loss,
    )
    failed = next(record for record in report.records if record.batch_id == "cand_02")
    assert failed.status == "failed"
    assert "simulated trainer failure" in failed.error
    assert "cand_02" not in report.selected_batch_ids


def test_trainer_that_touches_the_incumbent_is_refused() -> None:
    state = _FakeState().weights

    def leaking_trainer(copy_of_state: dict, batch: trials.CandidateBatch, *, iterations: int) -> dict:
        state["layer.bias"].add_(1.0)  # writes through to the incumbent through a shared reference
        return {"effect": 1.0}

    with pytest.raises(trials.IncumbentChangedError):
        trials.run_dream_trials(state, _candidate_batches(1), train_function=leaking_trainer,
                                selection_loss_function=_selection_loss)


# ----------------------------------------------------------------------------------------------------------------------
# F125 teacher failure and confidence browser
# ----------------------------------------------------------------------------------------------------------------------

_CONFIG = browser.TeacherBrowserConfig(low_margin_threshold=0.5, margin_definition="gold_logit - best_other_logit")


def _teacher_record(row_id: str, split: str, correct: bool, margin: float) -> dict:
    return {"row_id": row_id, "split": split, "checkpoint": "teacher_v2", "decode_mode": "greedy_shipped",
            "gold": "1", "produced": "1" if correct else "2", "correct": correct, "margin": margin,
            "evaluator_evidence": {"evaluator": "calc-evaluator-fixture-v1", "correct": correct}}


_RECORDS = [
    _teacher_record("t1", "train", True, 2.0),
    _teacher_record("t2", "train", False, 1.0),
    _teacher_record("t3", "train", True, 0.1),
    _teacher_record("t4", "selection", False, 0.5),  # exactly at the threshold: not low-margin
    _teacher_record("t5", "selection", True, 0.2),
]


def test_summary_counts_reconcile_with_the_input() -> None:
    summary = browser.summarize_teacher_records(_RECORDS, config=_CONFIG)
    assert summary["total"] == len(_RECORDS)
    assert summary["misses"] + summary["correct"] == summary["total"]
    assert sum(split["rows"] for split in summary["by_split"].values()) == summary["total"]
    assert sum(split["misses"] for split in summary["by_split"].values()) == summary["misses"]
    assert summary["by_split"]["train"]["rows"] == 3
    assert summary["misses"] == 2
    assert summary["low_margin"] == 2  # t3 (0.1) and t5 (0.2)
    assert summary["by_checkpoint"]["teacher_v2"]["rows"] == len(_RECORDS)
    assert summary["by_decode_mode"]["greedy_shipped"]["misses"] == 2


def test_low_confidence_flag_matches_the_declared_rule() -> None:
    flags = {row["row_id"]: row["low_margin"] for row in browser.browse_teacher_records(_RECORDS, config=_CONFIG,
                                                                                       page=1, page_size=10)["rows"]}
    assert flags == {"t1": False, "t2": False, "t3": True, "t4": False, "t5": True}


def test_browser_exposes_decode_mode_margin_definition_and_evaluator_evidence() -> None:
    page = browser.browse_teacher_records(_RECORDS, config=_CONFIG, page=1, page_size=1)
    row = page["rows"][0]
    assert row["checkpoint"] == "teacher_v2"
    assert row["decode_mode"] == "greedy_shipped"
    assert row["evaluator_evidence"]["evaluator"] == "calc-evaluator-fixture-v1"
    assert page["margin_definition"] == _CONFIG.margin_definition


def test_threshold_must_be_declared_by_the_caller() -> None:
    with pytest.raises(ValueError):
        browser.TeacherBrowserConfig(low_margin_threshold=None, margin_definition="gold_logit - best_other_logit")
    with pytest.raises(ValueError):
        browser.TeacherBrowserConfig(low_margin_threshold=0.5, margin_definition="")


def test_confidence_records_require_finite_margin_and_matching_evaluator_evidence() -> None:
    bad_margin = [_teacher_record("bad-margin", "train", True, float("nan"))]
    bad_evidence = [_teacher_record("bad-evidence", "train", True, 1.0)]
    bad_evidence[0]["evaluator_evidence"]["correct"] = False
    with pytest.raises(ValueError, match="non-finite margin"):
        browser.summarize_teacher_records(bad_margin, config=_CONFIG)
    with pytest.raises(ValueError, match="conflicts"):
        browser.summarize_teacher_records(bad_evidence, config=_CONFIG)


def test_training_targets_are_misses_or_low_margin_under_the_config_threshold() -> None:
    train_only = [record for record in _RECORDS if record["split"] == "train"]
    targets = browser.select_training_targets(train_only, config=_CONFIG)
    assert [record["row_id"] for record in targets] == ["t2", "t3"]


def test_final_eval_records_cannot_become_training_targets() -> None:
    leaking = _RECORDS + [_teacher_record("f1", "final_eval", False, 0.0)]
    with pytest.raises(browser.ProtectedSplitError):
        browser.select_training_targets(leaking, config=_CONFIG)


def test_final_eval_rows_are_hidden_from_the_default_page() -> None:
    records = _RECORDS + [_teacher_record("f1", "final_eval", False, 0.0)]
    page = browser.browse_teacher_records(records, config=_CONFIG, page=1, page_size=50)
    assert all(row["split"] != "final_eval" for row in page["rows"])
    assert page["hidden_protected_rows"] == 1


def test_final_eval_rows_show_only_as_inspection_under_authorization() -> None:
    records = _RECORDS + [_teacher_record("f1", "final_eval", False, 0.0)]
    page = browser.browse_teacher_records(records, config=_CONFIG, page=1, page_size=50,
                                          authorized_final_eval_inspection=True)
    final_rows = [row for row in page["rows"] if row["split"] == "final_eval"]
    assert len(final_rows) == 1
    assert final_rows[0]["inspection_only"] is True


def test_browser_pages_reconcile_with_the_total() -> None:
    first = browser.browse_teacher_records(_RECORDS, config=_CONFIG, page=1, page_size=2)
    last = browser.browse_teacher_records(_RECORDS, config=_CONFIG, page=3, page_size=2)
    assert len(first["rows"]) == 2
    assert len(last["rows"]) == 1
    assert first["total_rows"] == last["total_rows"] == 5


# ----------------------------------------------------------------------------------------------------------------------
# O39 checkpoint interpolation and soup evaluator
# ----------------------------------------------------------------------------------------------------------------------


def _bn_model(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))


def _state(model: nn.Module) -> dict:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _buffer_keys(model: nn.Module) -> set[str]:
    return {name for name, _ in model.named_buffers()}


def test_interpolation_endpoints_reproduce_the_source_checkpoints_exactly() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    buffers = _buffer_keys(_bn_model(1))
    at_zero = soup.interpolate_checkpoints(first, second, 0.0, buffer_keys=buffers)
    at_one = soup.interpolate_checkpoints(first, second, 1.0, buffer_keys=buffers)
    for name in first:
        assert torch.equal(at_zero.state[name], first[name]), name
        assert torch.equal(at_one.state[name], second[name]), name


def test_normalized_soup_weights_sum_to_one() -> None:
    weights = soup.normalize_soup_weights([2.0, 1.0, 1.0])
    assert weights == pytest.approx([0.5, 0.25, 0.25])
    assert math.isclose(sum(weights), 1.0, rel_tol=0, abs_tol=1e-12)


def test_negative_or_zero_total_soup_weights_are_refused() -> None:
    with pytest.raises(ValueError):
        soup.normalize_soup_weights([1.0, -0.5])
    with pytest.raises(ValueError):
        soup.normalize_soup_weights([0.0, 0.0])


def test_uniform_soup_of_two_is_the_midpoint_for_parameters() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    result = soup.soup_checkpoints([first, second], [1.0, 1.0], buffer_keys=_buffer_keys(_bn_model(1)))
    assert torch.allclose(result.state["0.weight"], 0.5 * first["0.weight"] + 0.5 * second["0.weight"])


def test_buffers_are_validated_not_averaged() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    buffers = _buffer_keys(_bn_model(1))
    second["1.running_mean"] = torch.randn(3)  # fresh BatchNorm stats are identical, so make these really differ
    assert not torch.equal(first["1.running_mean"], second["1.running_mean"])
    with pytest.raises(soup.BufferMismatchError):
        soup.soup_checkpoints([first, second], [1.0, 1.0], buffer_keys=buffers)


def test_identical_buffers_are_carried_through_unchanged() -> None:
    first = _state(_bn_model(1))
    second = _state(_bn_model(2))
    second["1.running_mean"] = first["1.running_mean"].clone()
    second["1.running_var"] = first["1.running_var"].clone()
    second["1.num_batches_tracked"] = first["1.num_batches_tracked"].clone()
    result = soup.soup_checkpoints([first, second], [1.0, 1.0], buffer_keys=_buffer_keys(_bn_model(1)))
    assert torch.equal(result.state["1.running_mean"], first["1.running_mean"])


def test_mismatched_shapes_are_refused() -> None:
    first = _state(_bn_model(1))
    second = _state(_bn_model(2))
    second["0.weight"] = torch.zeros(3, 5)
    with pytest.raises(soup.StructureMismatchError):
        soup.interpolate_checkpoints(first, second, 0.5, buffer_keys=_buffer_keys(_bn_model(1)))


def test_mismatched_key_sets_are_refused() -> None:
    first = _state(_bn_model(1))
    second = dict(_state(_bn_model(2)))
    del second["1.running_var"]
    with pytest.raises(soup.StructureMismatchError):
        soup.soup_checkpoints([first, second], [1.0, 1.0], buffer_keys=_buffer_keys(_bn_model(1)))


def test_frozen_shift_mismatch_is_refused() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    with pytest.raises(soup.FrozenShiftMismatchError):
        soup.soup_checkpoints([first, second], [1.0, 1.0], buffer_keys=_buffer_keys(_bn_model(1)),
                              frozen_shifts=[{"0.weight": 7}, {"0.weight": 6}])


def test_frozen_shifts_are_carried_to_the_soup_when_they_agree() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    result = soup.soup_checkpoints([first, second], [1.0, 1.0], buffer_keys=_buffer_keys(_bn_model(1)),
                                   frozen_shifts=[{"0.weight": 7}, {"0.weight": 7}])
    assert result.frozen_shifts == {"0.weight": 7}


def test_source_checkpoints_are_never_overwritten() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    copy_of_first = {name: tensor.clone() for name, tensor in first.items()}
    copy_of_second = {name: tensor.clone() for name, tensor in second.items()}
    soup.interpolate_checkpoints(first, second, 0.3, buffer_keys=_buffer_keys(_bn_model(1)))
    for name in first:
        assert torch.equal(first[name], copy_of_first[name])
        assert torch.equal(second[name], copy_of_second[name])


def test_interpolation_grid_records_each_coefficient_with_the_injected_accuracy() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    # Non-constant accuracy function reflecting varying weights across coefficients
    def weight_dependent_accuracy(state: Mapping[str, torch.Tensor]) -> float:
        val = float(state["0.weight"][0, 0].item())
        return round(0.5 + 0.3 * val, 4)

    spec = {"scale": 0.05, "code_minimum": -128, "code_maximum": 127, "representation": "int8"}
    records = soup.evaluate_interpolation_grid(
        first, second, coefficients=[0.0, 0.5, 1.0], buffer_keys=_buffer_keys(_bn_model(1)),
        selection_accuracy_function=weight_dependent_accuracy,
        quantization_spec=spec,
    )
    assert [record["coefficient"] for record in records] == [0.0, 0.5, 1.0]
    accuracies = [record["selection_accuracy"] for record in records]
    assert len(set(accuracies)) > 1  # Non-constant: strictly varies across coefficients
    assert all("quantization_effects" in record for record in records)
    assert all(record["quantization_effects"]["overall_mse"] >= 0 for record in records)


def test_quantized_endpoints_reproduce_source_checkpoints() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    buffers = _buffer_keys(_bn_model(1))
    spec = {"scale": 0.05, "code_minimum": -128, "code_maximum": 127, "representation": "int8"}
    res = soup.verify_quantized_endpoints(
        first, second, buffer_keys=buffers, quantization_spec=spec,
    )
    assert res["endpoint_0_reproduced"] is True
    assert res["endpoint_1_reproduced"] is True


def test_soup_rejects_mismatched_training_lineages() -> None:
    first, second = _state(_bn_model(1)), _state(_bn_model(2))
    buffers = _buffer_keys(_bn_model(1))
    with pytest.raises(soup.LineageMismatchError):
        soup.soup_checkpoints(
            [first, second], [1.0, 1.0], buffer_keys=buffers,
            lineages=["branch_run_A", "branch_run_B"],
        )


# ----------------------------------------------------------------------------------------------------------------------
# F89 branch tree view
# ----------------------------------------------------------------------------------------------------------------------


def _manifest(branch_hash: str, parents: list[str], protocol: str = "sel_v1", score: float = 0.5) -> dict:
    return {"branch_hash": branch_hash, "parent_hashes": parents, "data_recipe_hash": "r_" + branch_hash,
            "optimizer": "adam", "seed": 1, "iterations": 225, "evaluation_protocol": protocol,
            "selection_accuracy": score, "replicate_noise_band": 0.02}


def test_ancestry_follows_merges_as_a_dag() -> None:
    manifests = [_manifest("root", []), _manifest("A", ["root"]), _manifest("B", ["root"]),
                 _manifest("C", ["A", "B"])]  # soup: two parents
    view = tree.build_branch_tree(manifests)
    assert view.ancestors("C") == {"A", "B", "root"}
    assert view.ancestors("root") == set()


def test_missing_parent_is_flagged() -> None:
    view = tree.build_branch_tree([_manifest("child", ["ghost"])])
    assert view.missing_parents == [("child", "ghost")]


def test_branches_with_different_protocols_are_ranked_in_separate_groups() -> None:
    manifests = [_manifest("a", [], protocol="sel_v1", score=0.9), _manifest("b", [], protocol="sel_v2", score=0.1)]
    ranking = tree.build_branch_tree(manifests).rank_by_protocol()
    assert set(ranking) == {"sel_v1", "sel_v2"}
    assert ranking["sel_v1"] == ["a"]
    assert ranking["sel_v2"] == ["b"]


def test_cycles_and_duplicate_hashes_are_refused() -> None:
    with pytest.raises(ValueError):
        tree.build_branch_tree([_manifest("x", ["y"]), _manifest("y", ["x"])])
    with pytest.raises(ValueError):
        tree.build_branch_tree([_manifest("dup", []), _manifest("dup", [])])


# ----------------------------------------------------------------------------------------------------------------------
# F90 quadratic mixture fit
# ----------------------------------------------------------------------------------------------------------------------


def _simplex_points(count: int, components: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(count, components, generator=generator) * 2.0, dim=1)


def _scheffe_loss(points: torch.Tensor) -> torch.Tensor:
    # Known quadratic: 1.0 x1 + 2.0 x2 + 3.0 x3 + 4.0 x1x2 - 2.0 x1x3 + 1.5 x2x3
    x1, x2, x3 = points[:, 0], points[:, 1], points[:, 2]
    return 1.0 * x1 + 2.0 * x2 + 3.0 * x3 + 4.0 * x1 * x2 - 2.0 * x1 * x3 + 1.5 * x2 * x3


def test_known_scheffe_quadratic_is_recovered() -> None:
    points = _simplex_points(40, 3, seed=3)
    fit = quadratic.fit_quadratic_mixture(points.tolist(), _scheffe_loss(points).tolist(), ridge_lambda=1e-10)
    assert fit.status == "ok"
    assert fit.coefficients == pytest.approx([1.0, 2.0, 3.0, 4.0, -2.0, 1.5], abs=1e-5)


def test_rank_deficient_archive_reports_insufficient_evidence() -> None:
    points = [[0.5, 0.5, 0.0]] * 8  # identical mixtures: rank 1 for 6 features
    fit = quadratic.fit_quadratic_mixture(points, [0.3] * 8, ridge_lambda=1e-6)
    assert fit.status == "insufficient_evidence"
    assert fit.prediction_at(points[0]) is None


def test_too_few_runs_reports_insufficient_evidence() -> None:
    points = _simplex_points(4, 3, seed=5)
    fit = quadratic.fit_quadratic_mixture(points.tolist(), _scheffe_loss(points).tolist(), ridge_lambda=1e-6)
    assert fit.status == "insufficient_evidence"


def test_non_simplex_mixture_is_refused() -> None:
    with pytest.raises(ValueError):
        quadratic.fit_quadratic_mixture([[0.5, 0.6]] * 6, [0.1] * 6, ridge_lambda=1e-6)


def test_suggested_mixture_lies_on_the_simplex_and_is_the_grid_minimum() -> None:
    points = _simplex_points(40, 3, seed=7)
    fit = quadratic.fit_quadratic_mixture(points.tolist(), _scheffe_loss(points).tolist(), ridge_lambda=1e-10)
    suggestion = quadratic.suggest_best_mixture(fit, grid_steps=10)
    assert sum(suggestion.mixture) == pytest.approx(1.0)
    assert all(value >= 0.0 for value in suggestion.mixture)
    assert suggestion.predicted_loss == pytest.approx(min(
        fit.prediction_at(candidate) for candidate in quadratic.simplex_grid(3, 10)), abs=1e-9)
    assert suggestion.label == "prediction_only_requires_measurement"


def test_prediction_uncertainty_is_reported_and_nonnegative() -> None:
    points = _simplex_points(40, 3, seed=9)
    fit = quadratic.fit_quadratic_mixture(points.tolist(), _scheffe_loss(points).tolist(), ridge_lambda=1e-6)
    interval = fit.prediction_with_uncertainty([0.2, 0.3, 0.5])
    assert interval.standard_error >= 0.0
    assert fit.feature_basis == ["x1", "x2", "x3", "x1*x2", "x1*x3", "x2*x3"]
    assert fit.ridge_lambda == 1e-6
    assert fit.condition_number > 0.0


# ----------------------------------------------------------------------------------------------------------------------
# F91 recipe archive
# ----------------------------------------------------------------------------------------------------------------------


def test_identical_recipes_deduplicate_by_content() -> None:
    recipe_archive = archive.RecipeArchive()
    first_hash = recipe_archive.add_recipe([1 / 3, 2 / 3], parent_hashes=[], reward_metric="sel_acc", reward=0.5)
    second_hash = recipe_archive.add_recipe([0.333333333333333, 0.666666666667], parent_hashes=[],
                                            reward_metric="sel_acc", reward=0.5)
    assert first_hash == second_hash
    assert len(recipe_archive.recipes) == 1
    assert recipe_archive.duplicate_attempts == 1


def test_recipe_records_are_immutable() -> None:
    recipe_archive = archive.RecipeArchive()
    content_hash = recipe_archive.add_recipe([1.0, 0.0], parent_hashes=["p"], reward_metric="sel_acc", reward=0.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        recipe_archive.recipes[content_hash].reward = 0.9  # type: ignore[misc]


def test_novelty_is_the_minimum_l1_distance_to_the_archive() -> None:
    recipe_archive = archive.RecipeArchive()
    recipe_archive.add_recipe([1.0, 0.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.1)
    assert recipe_archive.novelty_distance([0.0, 1.0, 0.0]) == pytest.approx(2.0)
    assert recipe_archive.novelty_distance([0.5, 0.5, 0.0]) == pytest.approx(1.0)


def test_puct_score_matches_the_declared_formula() -> None:
    score = archive.puct_score(mean_reward=0.5, prior=0.2, visits=3, total_visits=10, exploration_coefficient=2.0)
    assert score == pytest.approx(0.5 + 2.0 * 0.2 * math.sqrt(10) / (1 + 3))


def test_puct_refuses_to_mix_reward_metrics() -> None:
    recipe_archive = archive.RecipeArchive()
    recipe_archive.add_recipe([1.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.1)
    recipe_archive.add_recipe([0.0, 1.0], parent_hashes=[], reward_metric="loss_drop", reward=0.2)
    with pytest.raises(ValueError):
        recipe_archive.reward_metric_for_comparison()


def test_lineage_is_stored_on_the_recipe() -> None:
    recipe_archive = archive.RecipeArchive()
    parent = recipe_archive.add_recipe([1.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.1)
    child = recipe_archive.add_recipe([0.5, 0.5], parent_hashes=[parent], reward_metric="sel_acc", reward=0.2)
    assert recipe_archive.recipes[child].parent_hashes == (parent,)


# ----------------------------------------------------------------------------------------------------------------------
# F92 branch alignment matrix
# ----------------------------------------------------------------------------------------------------------------------


def _weights(seed: int) -> dict:
    torch.manual_seed(seed)
    return {"layer0.weight": torch.randn(4, 3), "layer1.weight": torch.randn(2, 4)}


def test_identical_branches_score_one_where_defined() -> None:
    state = _weights(1)
    report = alignment.align_branches(state, {k: v.clone() for k, v in state.items()},
                                      frozen_shifts_a={}, frozen_shifts_b={})
    assert report.global_cosine == pytest.approx(1.0)
    assert all(value == pytest.approx(1.0) for value in report.per_layer_cosine.values())


def test_zero_norm_tensor_gives_no_cosine_not_zero() -> None:
    state = _weights(1)
    other = {k: v.clone() for k, v in state.items()}
    other["layer1.weight"] = torch.zeros(2, 4)
    report = alignment.align_branches(state, other, frozen_shifts_a={}, frozen_shifts_b={})
    assert report.per_layer_cosine["layer1.weight"] is None
    assert report.per_layer_cosine["layer0.weight"] == pytest.approx(1.0)


def test_orthogonal_layers_have_zero_cosine() -> None:
    a = {"w": torch.tensor([1.0, 0.0])}
    b = {"w": torch.tensor([0.0, 1.0])}
    report = alignment.align_branches(a, b, frozen_shifts_a={}, frozen_shifts_b={})
    assert report.global_cosine == pytest.approx(0.0, abs=1e-12)


def test_incompatible_topology_blocks_direct_comparison() -> None:
    a = _weights(1)
    b = {"layer0.weight": torch.randn(4, 3)}
    with pytest.raises(alignment.IncompatibleBranchError):
        alignment.align_branches(a, b, frozen_shifts_a={}, frozen_shifts_b={})


def test_shift_mismatch_is_reported_and_soup_is_never_ready() -> None:
    state = _weights(1)
    report = alignment.align_branches(state, {k: v.clone() for k, v in state.items()},
                                      frozen_shifts_a={"layer0.weight": 7}, frozen_shifts_b={"layer0.weight": 6})
    assert report.shift_compatible is False
    assert report.soup_ready is False  # screening heuristic only: actual evaluation still required


# ----------------------------------------------------------------------------------------------------------------------
# F93 per-layer learning-rate tier configurator
# ----------------------------------------------------------------------------------------------------------------------


class _TinyTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.block0 = nn.Linear(4, 4)
        self.block1 = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)


_TIERS = [
    tiers.LearningRateTier(name="rare", learning_rate=1e-4, name_pattern=r"embed\.weight|head\..*"),
    tiers.LearningRateTier(name="common", learning_rate=1e-3, name_pattern=r"block\d\..*"),
]


def test_every_trainable_parameter_is_in_exactly_one_group() -> None:
    model = _TinyTower()
    assignment = tiers.assign_parameters_to_tiers(model, _TIERS, frequency_corpus="train_chat_only")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert sorted(assignment) == sorted(trainable)
    assert set(assignment.values()) <= {"rare", "common"}


def test_unassigned_trainable_parameter_is_refused() -> None:
    model = _TinyTower()
    partial = [_TIERS[0]]  # block0/block1 have no tier
    with pytest.raises(tiers.TierAssignmentError):
        tiers.assign_parameters_to_tiers(model, partial, frequency_corpus="train_chat_only")


def test_parameter_matching_two_tiers_is_refused() -> None:
    model = _TinyTower()
    overlapping = [
        tiers.LearningRateTier(name="a", learning_rate=1e-4, name_pattern=r"block\d\..*"),
        tiers.LearningRateTier(name="b", learning_rate=1e-3, name_pattern=r"block0\..*|block1\..*"),
        tiers.LearningRateTier(name="c", learning_rate=1e-4, name_pattern=r"embed\.weight|head\..*"),
    ]
    with pytest.raises(tiers.TierAssignmentError):
        tiers.assign_parameters_to_tiers(model, overlapping, frequency_corpus="train_chat_only")


def test_frozen_parameters_are_excluded_and_optimizer_groups_do_not_duplicate() -> None:
    model = _TinyTower()
    model.block0.weight.requires_grad_(False)
    assignment = tiers.assign_parameters_to_tiers(model, _TIERS, frequency_corpus="train_chat_only")
    assert "block0.weight" not in assignment
    groups = tiers.build_optimizer_param_groups(model, _TIERS, assignment)
    parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))
    trainable_count = sum(1 for parameter in model.parameters() if parameter.requires_grad)
    assert len(parameter_ids) == trainable_count
    assert {group["learning_rate_tier"] for group in groups} == {"rare", "common"}
    assert all(group["lr"] == next(t.learning_rate for t in _TIERS if t.name == group["learning_rate_tier"])
               for group in groups)


def test_preview_reports_effective_learning_rate_per_parameter() -> None:
    model = _TinyTower()
    assignment = tiers.assign_parameters_to_tiers(model, _TIERS, frequency_corpus="train_chat_only")
    preview = tiers.preview_effective_learning_rates(assignment, _TIERS)
    by_name = {row["parameter_name"]: row for row in preview}
    assert by_name["block1.weight"]["learning_rate"] == pytest.approx(1e-3)
    assert by_name["embed.weight"]["learning_rate"] == pytest.approx(1e-4)


@pytest.mark.parametrize("protected", ["final_eval", "probe", "selection"])
def test_protected_split_statistics_cannot_define_tiers(protected: str) -> None:
    model = _TinyTower()
    with pytest.raises(tiers.ProtectedFrequencyCorpusError):
        tiers.assign_parameters_to_tiers(model, _TIERS, frequency_corpus=protected)
