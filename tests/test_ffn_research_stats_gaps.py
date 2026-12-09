"""Tests for spec-body gaps in R40 (noise floor) and R53 (wild-probe audit report) [host].

Validates:
- R40: stochastic noise recovery (synthetic noisy replicates recover expected variance),
  interval-method label, dev/selection-only split guard, null-vs-zero repeat variance.
- R53: paired bootstrap intervals (via research/statistics.py), output role restriction,
  null-vs-zero bucket uncertainty, and adversarial input rejection.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from tools.ffn_observatory.research import noise_floor, probe_audit
from tools.ffn_observatory.research.split_access import SplitAccessDenied
from tools.ffn_observatory.research.split_registry import freeze_probe_split

# ==============================================================================
# R40: Noise floor tool spec-body gaps
# ==============================================================================


def test_r40_stochastic_noise_recovery_recovers_known_variance() -> None:
    """Gate: synthetic noisy replicates recover expected variance."""
    rng = np.random.default_rng(42)
    number_of_rows = 500
    repeats_per_seed = 40
    # Three seeds with distinct underlying Bernoulli success probabilities
    seed_probs = {"seed_a": 0.40, "seed_b": 0.60, "seed_c": 0.80}

    replicates = {}
    for seed_name, p in seed_probs.items():
        seed_repeats = []
        for _ in range(repeats_per_seed):
            # Draw independent Bernoulli trials for each repeat
            row_bools = (rng.random(number_of_rows) < p).tolist()
            seed_repeats.append(row_bools)
        replicates[seed_name] = seed_repeats

    report = noise_floor.summarize_noise_floor(
        replicates,
        bootstrap_resamples=500,
        bootstrap_seed=123,
        split="selection",
    )

    # Theoretical expectation:
    # For repeat accuracy A ~ Binomial(N, p)/N: Var(A) = p(1-p)/N.
    # Averaged across seeds:
    expected_within_seed_var = np.mean([p * (1.0 - p) / number_of_rows for p in seed_probs.values()])
    # Between-seed variance of sample means:
    # Var(mean(A_s)) = Var(p_s) + expected_within / repeats_per_seed
    p_values = list(seed_probs.values())
    expected_between_seed_var = float(np.var(p_values, ddof=1))

    # Check recovery within statistical tolerance (sampling variability over 40 repeats)
    assert report["within_seed_repeat_variance"] == pytest.approx(expected_within_seed_var, rel=0.15)
    assert report["between_seed_variance"] == pytest.approx(expected_between_seed_var, rel=0.10)
    assert report["number_of_rows"] == number_of_rows
    assert report["number_of_seeds"] == 3


def test_r40_deterministic_repeats_zero_variance_without_universal_certainty() -> None:
    """Gate: identical deterministic repeats report zero repeat variance without universal certainty."""
    number_of_rows = 80
    deterministic_replicates = {
        "seed_1": [[(i % 2 == 0) for i in range(number_of_rows)]] * 3,
        "seed_2": [[(i % 3 == 0) for i in range(number_of_rows)]] * 3,
    }

    report = noise_floor.summarize_noise_floor(deterministic_replicates, split="development")

    # Real zero repeat variance
    assert report["within_seed_repeat_variance"] == 0.0
    assert report["within_seed_repeat_sd"] == 0.0
    assert report["between_seed_variance"] > 0.0

    # Must contain assumptions explaining that sample zero variance does not guarantee
    # universal certainty across untested evaluations
    assert "assumptions" in report
    assumptions_text = " ".join(report["assumptions"]).lower()
    assert "universal certainty" in assumptions_text or "certainty" in assumptions_text


def test_r40_interval_method_label_present() -> None:
    """Gap: interval-method label must be recorded."""
    replicates = {
        "s1": [[True, False, True], [True, True, False]],
        "s2": [[False, True, True], [False, False, True]],
    }
    report = noise_floor.summarize_noise_floor(replicates, bootstrap_resamples=100, bootstrap_seed=42)

    assert "interval_method" in report
    assert report["interval_method"] == "paired_bootstrap_percentile_95"
    assert report["paired_bootstrap_95_interval"] is not None


def test_r40_dev_selection_guard_refuses_protected_splits() -> None:
    """Gap: dev/selection-only guard refuses protected and final evaluation splits."""
    valid_replicates = {
        "s1": [[True, False], [False, True]],
        "s2": [[True, True], [True, False]],
    }

    # Protected splits must raise ValueError
    for forbidden_split in ("final_eval", "probe", "test", "final", "protected", "unknown_split"):
        with pytest.raises(ValueError, match="split .* not allowed"):
            noise_floor.summarize_noise_floor(valid_replicates, split=forbidden_split)

    # Allowed splits must pass
    for allowed_split in ("selection", "development", "dev"):
        rep = noise_floor.summarize_noise_floor(valid_replicates, split=allowed_split)
        assert rep["split"] == allowed_split


def test_r40_null_versus_zero_repeat_noise() -> None:
    """Null vs Zero: distinguish real zero variance from undefined/missing variance."""
    # Real zero: deterministic identical repeats
    zero_runs = {
        "s1": [[True, True], [True, True]],
        "s2": [[False, False], [False, False]],
    }
    rep_zero = noise_floor.summarize_noise_floor(zero_runs)
    assert rep_zero["within_seed_repeat_variance"] == 0.0
    assert rep_zero["within_seed_repeat_variance"] is not None

    # Undefined/missing: single repeat cannot compute sample variance (raises ValueError)
    single_repeat = {
        "s1": [[True, True]],
        "s2": [[False, False]],
    }
    with pytest.raises(ValueError, match="at least two repeats"):
        noise_floor.summarize_noise_floor(single_repeat)


# ==============================================================================
# R53: Wild-probe audit report spec-body gaps
# ==============================================================================


def _make_probe_rows(class_name: str, digit_length: int, outcomes: list[bool], prefix: str = "") -> list[dict]:
    return [
        {
            "row_id": f"{prefix}{class_name}_{digit_length}_{idx}",
            "class": class_name,
            "digit_length": digit_length,
            "correct": outcome,
        }
        for idx, outcome in enumerate(outcomes)
    ]


def test_r53_paired_bootstrap_interval_computed_per_bucket_and_overall() -> None:
    """Gap: paired bootstrap interval must be computed using research/statistics.py."""
    # Reference: 25 rows in class A (dl 2), all correct (100%)
    # Candidate: 25 rows in class A (dl 2), 20 correct (80%) -> exact drop = -20.0 percentage points
    # Reference: 20 rows in class B (dl 3), 10 correct (50%)
    # Candidate: 20 rows in class B (dl 3), 10 correct (50%) -> exact drop = 0.0 percentage points
    ref_rows = (
        _make_probe_rows("A", 2, [True] * 25)
        + _make_probe_rows("B", 3, [True] * 10 + [False] * 10)
    )
    cand_rows = (
        _make_probe_rows("A", 2, [True] * 20 + [False] * 5)
        + _make_probe_rows("B", 3, [True] * 10 + [False] * 10)
    )

    report = probe_audit.audit_candidate_against_reference(
        cand_rows,
        ref_rows,
        bootstrap_resamples=300,
        bootstrap_seed=42,
    )

    # Class A interval: paired drop is -20.0 pp
    bucket_a = report["by_class"]["A"]
    assert bucket_a["status"] == "compared"
    assert bucket_a["difference_points"] == Fraction(-20)
    assert bucket_a["flagged"] is True
    assert "paired_interval" in bucket_a
    assert bucket_a["paired_interval"] is not None
    low_a, high_a = bucket_a["paired_interval"]
    assert low_a <= -20.0 <= high_a

    # Class B interval: paired drop is 0.0 pp
    bucket_b = report["by_class"]["B"]
    assert bucket_b["status"] == "compared"
    assert bucket_b["difference_points"] == Fraction(0)
    assert bucket_b["flagged"] is False
    assert bucket_b["paired_interval"] is not None
    low_b, high_b = bucket_b["paired_interval"]
    assert low_b <= 0.0 <= high_b

    # Digit length 2 interval matches class A drop
    dl2 = report["by_digit_length"][2]
    assert dl2["paired_interval"] is not None
    assert dl2["paired_interval"][0] <= -20.0 <= dl2["paired_interval"][1]

    # Overall interval present
    assert "overall_paired_interval" in report
    assert report["overall_paired_interval"] is not None
    assert report["interval_method"] == "paired-percentile-bootstrap"


def test_r53_output_role_restriction_enforced() -> None:
    """Gap: detailed protected results are visible only to the authorized audit role."""
    ref_rows = _make_probe_rows("A", 1, [True, False])
    cand_rows = _make_probe_rows("A", 1, [True, True])

    # audit_candidate_against_reference with unauthorized role must raise PermissionError
    for forbidden_role in ("viewer", "selection_search", "unauthorized", "monitor", "guest"):
        with pytest.raises(PermissionError, match="authorized audit role"):
            probe_audit.audit_candidate_against_reference(
                cand_rows,
                ref_rows,
                role=forbidden_role,
            )
        with pytest.raises(PermissionError, match="authorized audit role"):
            probe_audit.audit_candidate_against_reference(
                cand_rows,
                ref_rows,
                output_role=forbidden_role,
            )

    # Authorized audit roles must succeed
    for allowed_role in ("audit", "e047_audit"):
        res = probe_audit.audit_candidate_against_reference(
            cand_rows,
            ref_rows,
            role=allowed_role,
        )
        assert res["output_role"] == allowed_role


def test_r53_frozen_probe_audit_role_and_principal_restrictions(tmp_path: Path) -> None:
    """Gate: audit_frozen_probe rejects non-audit principals and non-audit caller roles."""
    candidate_path = tmp_path / "candidate.jsonl"
    probe_data = [{"row_id": "r1", "class": "A", "digit_length": 1, "correct": True}]
    candidate_path.write_text("".join(json.dumps(r) + "\n" for r in probe_data), encoding="utf-8")
    frozen_dir = tmp_path / "frozen"
    freeze_probe_split(
        candidate_path=candidate_path,
        frozen_directory=frozen_dir,
        overlap_count=0,
        overlap_report="zero overlaps",
    )
    log_file = tmp_path / "access.log"

    # Unauthorized role raises PermissionError
    with pytest.raises(PermissionError, match="authorized audit role"):
        probe_audit.audit_frozen_probe(
            probe_data,
            frozen_directory=frozen_dir,
            log_path=log_file,
            role="viewer",
        )

    # Monitor principal (allowed to read probe for monitoring) is NOT authorized for wild-probe audit report
    with pytest.raises(SplitAccessDenied, match="not authorized for wild-probe audit"):
        probe_audit.audit_frozen_probe(
            probe_data,
            frozen_directory=frozen_dir,
            log_path=log_file,
            principal="monitor",
        )

    # Authorized audit principal succeeds
    report = probe_audit.audit_frozen_probe(
        probe_data,
        frozen_directory=frozen_dir,
        log_path=log_file,
        principal="e047_audit",
        role="audit",
    )
    assert report["probe_access"]["principal"] == "e047_audit"
    assert report["probe_access"]["output_role"] == "audit"


def test_r53_null_versus_zero_bucket_uncertainty() -> None:
    """Null vs Zero: distinguish empty unknown bucket from real zero difference."""
    # Row in class A only; class B and digit lengths 3..6 are empty
    ref_rows = _make_probe_rows("A", 2, [True] * 10)
    cand_rows = _make_probe_rows("A", 2, [True] * 10)  # exact match -> 0.0 pp diff

    report = probe_audit.audit_candidate_against_reference(cand_rows, ref_rows)

    # Class A: compared, real 0.0 diff, paired interval is [0.0, 0.0]
    bucket_a = report["by_class"]["A"]
    assert bucket_a["status"] == "compared"
    assert bucket_a["difference_points"] == Fraction(0)
    assert bucket_a["flagged"] is False
    assert bucket_a["paired_interval"] == [0.0, 0.0]

    # Digit length 6: empty on both sides -> unknown, flagged is None, paired_interval is None
    bucket_dl6 = report["by_digit_length"][6]
    assert bucket_dl6["status"] == "unknown"
    assert bucket_dl6["difference_points"] is None
    assert bucket_dl6["flagged"] is None
    assert bucket_dl6["paired_interval"] is None
    assert bucket_dl6["small_bucket_uncertainty"] is None


def test_r53_adversarial_mismatched_and_malformed_inputs() -> None:
    """Negative/adversarial: reject mismatched rows, malformed types."""
    base_rows = _make_probe_rows("A", 1, [True, False])

    # Mismatched row count
    with pytest.raises(ValueError, match="identical probe rows"):
        probe_audit.audit_candidate_against_reference(base_rows[:1], base_rows)

    # Mismatched row IDs
    cand_wrong_id = [{"row_id": "other", "class": "A", "digit_length": 1, "correct": True}, base_rows[1]]
    with pytest.raises(ValueError, match="row_id sets differ"):
        probe_audit.audit_candidate_against_reference(cand_wrong_id, base_rows)

    # Mismatched class for same row_id
    cand_wrong_class = [{"row_id": base_rows[0]["row_id"], "class": "Z", "digit_length": 1, "correct": True}, base_rows[1]]
    with pytest.raises(ValueError, match="different class or digit length"):
        probe_audit.audit_candidate_against_reference(cand_wrong_class, base_rows)
