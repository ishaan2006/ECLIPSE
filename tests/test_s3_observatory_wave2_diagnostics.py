"""Wave 2 diagnostics acceptance tests: D1 probe, F67 budget ladder, F72 keyed memory, F68/F69 pointer and shuffled
controls for E041b, F53 wild-probe audit for E047. CPU-only, synthetic fixtures; no model, no eval data [host]."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from tools.ffn_observatory.research.budget_ladder import summarize_budget_ladder, validate_budget_ladder_spec
from tools.ffn_observatory.research.keyed_memory import (
    KeyedMemorySpec,
    run_keyed_memory_episode,
)
from tools.ffn_observatory.research.linear_probe import run_linear_probe_with_controls
from tools.ffn_observatory.research.monitor_probe import OVERFIT_PROBE_DROP_POINTS
from tools.ffn_observatory.research.pointer_preview import (
    pointer_auxiliary_objective,
    preview_pointer_supervision,
    target_distribution_over_eligible_sources,
)
from tools.ffn_observatory.research.probe_audit import audit_candidate_against_reference
from tools.ffn_observatory.research.shuffled_controls import make_shuffled_target_control

# ---------- D1: linear probe ----------


def _families_and_labels(rng, number_of_families, rows_per_family, number_of_classes):
    labels = rng.integers(0, number_of_classes, size=number_of_families * rows_per_family)
    families = np.repeat([f"template_family_{i}" for i in range(number_of_families)], rows_per_family)
    return labels, families


def test_synthetic_linearly_encoded_label_is_recovered_above_shuffled_control() -> None:
    rng = np.random.default_rng(0)
    number_of_classes, dimension = 4, 16
    centers = rng.normal(size=(number_of_classes, dimension)) * 2.0
    labels, families = _families_and_labels(rng, 8, 60, number_of_classes)
    family_offsets = rng.normal(scale=0.5, size=(8, dimension))
    family_index = np.array([int(name.rsplit("_", 1)[1]) for name in families])
    features = centers[labels] + family_offsets[family_index] + rng.normal(scale=0.5, size=(len(labels), dimension))

    report = run_linear_probe_with_controls(features, labels, families, seed=1)

    assert report["held_out_accuracy"] >= 0.9
    assert report["shuffled_label_control_accuracy"] <= 0.5
    assert report["held_out_accuracy"] > report["shuffled_label_control_accuracy"] + 0.3


def _random_label_fixture(fixture_seed: int):
    """Labels and features independent of each other, 8 families x 100 rows; 2 held-out families = 200 held-out rows."""
    rng = np.random.default_rng(fixture_seed)
    features = rng.normal(size=(800, 16))
    labels = rng.integers(0, 4, size=800)
    families = np.repeat([f"template_family_{i}" for i in range(8)], 100)
    return features, labels, families


RANDOM_LABEL_CHANCE = 0.25
RANDOM_LABEL_HELD_OUT_ROWS = 200
RANDOM_LABEL_STANDARD_ERROR = math.sqrt(RANDOM_LABEL_CHANCE * (1 - RANDOM_LABEL_CHANCE) / RANDOM_LABEL_HELD_OUT_ROWS)


def test_random_label_single_fixture_is_within_two_se_of_held_out_majority_rate() -> None:
    features, labels, families = _random_label_fixture(2)

    report = run_linear_probe_with_controls(features, labels, families, seed=3)

    assert report["held_out_rows"] == RANDOM_LABEL_HELD_OUT_ROWS
    assert report["chance_accuracy"] == pytest.approx(RANDOM_LABEL_CHANCE)
    # 2 SE computed at p = chance (0.0306), centred on the held-out majority-class rate
    assert abs(report["held_out_accuracy"] - report["held_out_majority_class_rate"]) <= 2 * RANDOM_LABEL_STANDARD_ERROR


def test_random_label_accuracy_averages_to_chance_over_fixed_replicates() -> None:
    # Replicate seeds fixed before running: 40 independent random-label fixtures, seeds 1000..1039.
    accuracies = []
    for fixture_seed in range(1000, 1040):
        features, labels, families = _random_label_fixture(fixture_seed)
        report = run_linear_probe_with_controls(features, labels, families, seed=fixture_seed - 1000)
        accuracies.append(report["held_out_accuracy"])
    standard_error_of_mean = RANDOM_LABEL_STANDARD_ERROR / math.sqrt(len(accuracies))

    assert abs(float(np.mean(accuracies)) - RANDOM_LABEL_CHANCE) <= 2 * standard_error_of_mean


def test_held_out_families_are_disjoint_from_development_and_selection_families() -> None:
    rng = np.random.default_rng(4)
    features = rng.normal(size=(400, 8))
    labels = rng.integers(0, 2, size=400)
    _, families = _families_and_labels(rng, 8, 50, 2)

    report = run_linear_probe_with_controls(features, labels, families, seed=5, number_of_held_out_families=2)

    held_out = set(report["held_out_families"])
    assert len(held_out) == 2
    assert held_out.isdisjoint(report["development_families"])
    assert held_out.isdisjoint(report["selection_families"])


@pytest.mark.parametrize(
    "bad_features, bad_labels, bad_families",
    [
        (np.zeros((10, 3)), np.zeros(9, dtype=int), ["f"] * 10),  # length mismatch
        (np.full((10, 3), np.nan), np.zeros(10, dtype=int), ["f"] * 10),  # non-finite features
    ],
)
def test_probe_rejects_bad_inputs_fail_fast(bad_features, bad_labels, bad_families) -> None:
    with pytest.raises(ValueError):
        run_linear_probe_with_controls(bad_features, bad_labels, bad_families, seed=0)


# ---------- F67: budget ladder runner (E045 tool) ----------


def _settings(values_and_flags):
    return {
        "knob_name": "example_budget_knob",
        "settings": [
            {"setting_id": f"s{index}", "value": value, "is_noop": flag}
            for index, (value, flag) in enumerate(values_and_flags)
        ],
    }


def test_budget_ladder_rejects_missing_noop_setting() -> None:
    with pytest.raises(ValueError, match="no-op"):
        validate_budget_ladder_spec(_settings([(1, False), (2, False), (3, False)]))


def test_budget_ladder_rejects_fewer_than_three_settings() -> None:
    with pytest.raises(ValueError, match="three"):
        validate_budget_ladder_spec(_settings([(0, True), (1, False)]))


def test_budget_ladder_rejects_duplicate_values_and_two_noops() -> None:
    with pytest.raises(ValueError):
        validate_budget_ladder_spec(_settings([(0, True), (0, False), (1, False)]))
    with pytest.raises(ValueError):
        validate_budget_ladder_spec(_settings([(0, True), (1, True), (2, False)]))


def test_budget_ladder_flags_large_adjacent_jump_without_calling_it_invalid() -> None:
    spec = _settings([(0, True), (1, False), (2, False)])
    measurements = {
        "s0": [0.80, 0.80, 0.81],
        "s1": [0.79, 0.80, 0.79],
        "s2": [0.50, 0.51, 0.49],
    }
    summary = summarize_budget_ladder(spec, measurements, effect_threshold_points=10.0)

    noop_mean = (0.80 + 0.80 + 0.81) / 3
    assert summary["noop_mean"] == pytest.approx(noop_mean)
    assert summary["settings"][0]["mean"] == pytest.approx(noop_mean)
    flags = summary["adjacent_jump_flags"]
    assert [flag["flagged"] for flag in flags] == [False, True]
    assert flags[1]["threshold_points"] == 10.0
    assert "invalid" not in str(summary).lower()


def test_e045_declared_ladder_has_exact_settings_and_noop() -> None:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments/s3-e040-e041b-tools/e045_budget_ladder.json"
    spec = json.loads(path.read_text())
    settings = validate_budget_ladder_spec(spec)
    assert [(item["value"], item["is_noop"]) for item in settings] == [
        (0.5, False), (1.0, False), (1.5, True), (2.0, False), (3.0, False)
    ]


def test_optimizer_comparison_requires_matched_replicated_evidence() -> None:
    from tools.ffn_observatory.research.optimizer_compare import compare_optimizer_runs

    common = {
        "implementation": "test-adapter", "code_revision": "abc", "hyperparameters": {},
        "parameter_groups": [{"name": "shifts", "trainable": False}],
        "data_fingerprint": "data", "initialization_fingerprint": "init", "training_budget": 300,
        "loss_curve": [1.0], "update_norms": [0.1], "shifts": [0],
        "quantization_diagnostics": {"clamps": 0},
    }
    runs = [
        {**common, "optimizer": "AdamW", "replicate": seed} for seed in (0, 1)
    ] + [
        {**common, "optimizer": "Muon", "replicate": seed} for seed in (0, 1)
    ]
    report = compare_optimizer_runs(runs)
    assert report["may_claim_optimizer_superiority"] is True
    assert all(item["excluded_parameter_groups"][0]["groups"][0]["name"] == "shifts" for item in report["comparisons"])
    assert report["measurement_label"] == "[host]"


# ---------- F72: keyed memory simulator (E046 ceiling) ----------


def test_keyed_memory_collision_matches_handwritten_result() -> None:
    spec = KeyedMemorySpec(
        key_dimension=2,
        value_dimension=1,
        learning_rate_eta=0.5,
        normalization="none",
        update_order="retrieve_before_update",
    )
    key = np.array([1.0, 0.0])
    results = run_keyed_memory_episode(spec, [(key, np.array([2.0])), (key, np.array([5.0]))])

    # first write: M = 0.5 * 2 * [1, 0]; retrieve before update = 0 (empty memory)
    # second write: retrieve before = 1; M = M + 0.5 * (5 - 1) * [1, 0] -> retrieval of key = 3
    assert results["reported_retrievals"][0] == pytest.approx([0.0])
    assert results["reported_retrievals"][1] == pytest.approx([1.0])
    assert results["final_memory"] == pytest.approx(np.array([[3.0, 0.0]]))
    assert results["oracle_keys_used"] is True


def test_keyed_memory_retrieve_after_update_reports_new_value_and_unit_norm_keys() -> None:
    spec = KeyedMemorySpec(
        key_dimension=2,
        value_dimension=1,
        learning_rate_eta=1.0,
        normalization="unit_norm_keys",
        update_order="retrieve_after_update",
    )
    results = run_keyed_memory_episode(spec, [(np.array([3.0, 4.0]), np.array([1.0]))])

    # unit key = [0.6, 0.8]; M = 1 * (1 - 0) * [0.6, 0.8]; retrieval after update = 0.36 + 0.64 = 1
    assert results["reported_retrievals"][0] == pytest.approx([1.0])
    assert results["final_memory"] == pytest.approx(np.array([[0.6, 0.8]]))


def test_keyed_memory_orthonormal_keys_retrieve_exactly_and_do_not_interfere() -> None:
    spec = KeyedMemorySpec(
        key_dimension=3,
        value_dimension=2,
        learning_rate_eta=1.0,
        normalization="none",
        update_order="retrieve_after_update",
    )
    keys = np.eye(3)
    values = [np.array([1.0, 2.0]), np.array([-3.0, 0.5]), np.array([4.0, 4.0])]
    writes = list(zip(keys, values, strict=True))
    results = run_keyed_memory_episode(spec, writes)
    for retrieval, expected in zip(results["reported_retrievals"], values, strict=True):
        assert retrieval == pytest.approx(expected)


@pytest.mark.parametrize(
    "overrides",
    [
        {"quantization_policy": "int8"},  # not supported by this simulator
        {"normalization": "per_batch"},
        {"update_order": "sometimes"},
        {"key_dimension": 0},
    ],
)
def test_keyed_memory_spec_rejects_unsupported_declarations(overrides) -> None:
    fields = {"key_dimension": 2, "value_dimension": 1, "learning_rate_eta": 1.0, "normalization": "none",
              "update_order": "retrieve_before_update"}
    fields.update(overrides)
    with pytest.raises(ValueError):
        run_keyed_memory_episode(KeyedMemorySpec(**fields), [])


def test_keyed_memory_rejects_zero_norm_key_under_unit_norm_normalization() -> None:
    spec = KeyedMemorySpec(key_dimension=2, value_dimension=1, learning_rate_eta=1.0,
                           normalization="unit_norm_keys", update_order="retrieve_before_update")
    with pytest.raises(ValueError):
        run_keyed_memory_episode(spec, [(np.zeros(2), np.array([1.0]))])


# ---------- F68: pointer-supervision preview (E041b) ----------


def test_target_mass_over_eligible_sources_sums_to_one_and_excludes_sourceless_positions() -> None:
    eligible = np.array([[True, False, True, False], [False, False, False, False], [True, True, True, False]])
    target, supervised = target_distribution_over_eligible_sources(eligible)

    assert supervised.tolist() == [True, False, True]
    assert target[0].tolist() == pytest.approx([0.5, 0.0, 0.5, 0.0])
    assert target[1].sum() == 0.0  # source-less row is excluded, not normalised
    assert target[supervised].sum(axis=1) == pytest.approx(np.ones(2))


def test_pointer_preview_loss_matches_training_objective_and_does_not_mutate_inputs() -> None:
    attention = np.array([[0.5, 0.25, 0.25, 0.0]])
    eligible = np.array([[True, False, True, False]])
    original_attention = attention.copy()

    preview = preview_pointer_supervision(attention, eligible, coefficient=1.0)
    objective = pointer_auxiliary_objective(attention, eligible, coefficient=1.0)

    # target = [0.5, 0, 0.5, 0]; loss = -(0.5 ln 0.5 + 0.5 ln 0.25)
    expected_loss = -(0.5 * np.log(0.5) + 0.5 * np.log(0.25))
    assert preview["loss_per_supervised_row"] == pytest.approx([expected_loss])
    assert preview["actual_mass_on_eligible_sources"] == pytest.approx([0.75])
    assert preview["objective_value"] == pytest.approx(objective)
    assert preview["objective_value"] == pytest.approx(expected_loss)
    assert np.array_equal(attention, original_attention)


def test_pointer_preview_rejects_attention_rows_that_do_not_sum_to_one() -> None:
    with pytest.raises(ValueError):
        preview_pointer_supervision(np.array([[0.5, 0.2]]), np.array([[True, True]]), coefficient=1.0)


# ---------- F69: shuffled-target control generator (E041b) ----------


def _control_rows():
    rows = []
    for index in range(12):
        rows.append(
            {
                "row_id": f"row_{index}",
                "split": "selection" if index < 8 else "training",
                "length_bucket": index % 2,
                "target": index % 3,
            }
        )
    return rows


def test_shuffled_control_preserves_row_count_and_length_buckets_within_split() -> None:
    rows = _control_rows()
    control, summary = make_shuffled_target_control(rows, seed=7)

    assert len(control) == len(rows)
    assert [row["row_id"] for row in control] == [row["row_id"] for row in rows]
    assert [row["length_bucket"] for row in control] == [row["length_bucket"] for row in rows]
    source_by_id = {row["row_id"]: row for row in rows}
    for row in control:
        donor = source_by_id[row["control_source_row_id"]]
        assert donor["split"] == source_by_id[row["row_id"]]["split"]
        assert donor["length_bucket"] == row["length_bucket"]
        assert row["control_target"] == donor["target"]
    assert summary["row_count"] == len(rows)


def test_shuffled_control_has_no_identity_mapping_when_avoidable_and_counts_accidental_hits() -> None:
    rows = _control_rows()
    control, summary = make_shuffled_target_control(rows, seed=7)

    assert all(row["control_source_row_id"] != row["row_id"] for row in control)
    assert summary["unavoidable_identity_rows"] == 0
    accidental = sum(1 for row in control if row["control_target"] == row["target"])
    assert summary["accidental_correct_targets"] == accidental


def test_shuffled_control_reports_unavoidable_singleton_strata_and_is_deterministic() -> None:
    rows = _control_rows() + [{"row_id": "lonely", "split": "final_probe", "length_bucket": 9, "target": 1}]
    first, first_summary = make_shuffled_target_control(rows, seed=11)
    second, _ = make_shuffled_target_control(rows, seed=11)

    assert first == second
    assert first_summary["unavoidable_identity_rows"] == 1
    lonely = next(row for row in first if row["row_id"] == "lonely")
    assert lonely["control_source_row_id"] == "lonely"


# ---------- F53: wild-probe audit report (E047) ----------


def _probe_rows(class_name, digit_length, correct_flags):
    return [
        {"row_id": f"{class_name}_{digit_length}_{index}", "class": class_name, "digit_length": digit_length,
         "correct": flag}
        for index, flag in enumerate(correct_flags)
    ]


def test_audit_flags_class_at_exactly_minus_two_points_and_not_minus_one_point_nine() -> None:
    reference = _probe_rows("A", 1, [True] * 50 + [False] * 50)  # 50 of 100
    candidate_boundary = _probe_rows("A", 1, [True] * 48 + [False] * 52)  # 48 of 100: exactly -2.0 points
    candidate_near = _probe_rows("A", 1, [True] * 49 + [False] * 51)  # 49 of 100: -1.0 point

    boundary_report = audit_candidate_against_reference(candidate_boundary, reference)
    near_report = audit_candidate_against_reference(candidate_near, reference)

    assert OVERFIT_PROBE_DROP_POINTS == 2.0
    assert boundary_report["by_class"]["A"]["flagged"] is True
    assert boundary_report["by_class"]["A"]["difference_points"] == Fraction(-2)
    assert near_report["by_class"]["A"]["flagged"] is False


def test_audit_flags_digit_length_bucket_and_treats_empty_buckets_as_unknown() -> None:
    reference = _probe_rows("A", 2, [True] * 10) + _probe_rows("B", 3, [True] * 10)
    candidate = _probe_rows("A", 2, [True] * 7 + [False] * 3) + _probe_rows("B", 3, [True] * 10)

    report = audit_candidate_against_reference(candidate, reference)

    assert report["by_digit_length"][2]["flagged"] is True
    assert report["by_digit_length"][6]["status"] == "unknown"
    assert report["by_digit_length"][6]["flagged"] is None


def test_audit_rejects_non_identical_probe_row_sets() -> None:
    reference = _probe_rows("A", 1, [True, False])
    candidate = _probe_rows("A", 1, [True, True])
    candidate[1]["row_id"] = "different"
    with pytest.raises(ValueError):
        audit_candidate_against_reference(candidate, reference)
