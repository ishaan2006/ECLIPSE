"""Numerical and bounds tests for bounded co-activation statistics."""

import numpy as np
import pytest

from tools.ffn_observatory.coactivation import (
    CoactivationAccumulator,
    CoactivationError,
    analyze_coactivation,
)


def test_handwritten_vectors_have_exact_support_and_coefficients():
    # A=[1,1,0,0], B=[1,0,1,0], C=[0,1,1,0].
    activity = np.array(
        [[1, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 0]], dtype=bool
    )
    result = analyze_coactivation(activity, bank_id="layer:2/routed:0")
    assert result.N == 4
    assert result.n_i == (2, 2, 2)
    assert result.n_ij == ((2, 1, 1), (1, 2, 1), (1, 1, 2))
    assert result.pair(0, 1).to_dict() == {
        "N": 4, "n_i": 2, "n_j": 2, "n_ij": 1, "jaccard": 1 / 3, "phi": 0.0
    }
    assert result.pair(0, 0).phi == 1.0
    assert result.to_dict()["pairs"][0]["n_ij"] == 1


def test_identical_activity_has_unit_jaccard_and_phi():
    result = analyze_coactivation(np.array([[1, 1], [0, 0], [1, 1]], dtype=bool))
    pair = result.pair(0, 1)
    assert (pair.N, pair.n_i, pair.n_j, pair.n_ij) == (3, 2, 2, 2)
    assert pair.jaccard == 1.0
    assert pair.phi == pytest.approx(1.0)


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros((4, 2), dtype=bool),
        np.ones((4, 2), dtype=bool),
        np.array([[1, 0], [1, 1], [1, 0]], dtype=bool),
    ],
)
def test_undefined_denominators_are_null(vectors):
    pair = analyze_coactivation(vectors).pair(0, 1)
    if not vectors[:, 0].any() and not vectors[:, 1].any():
        assert pair.jaccard is None
    assert pair.phi is None


def test_subset_limit_requires_explicit_budget_and_respects_requested_budget():
    activity = np.zeros((1, 257), dtype=bool)
    with pytest.raises(CoactivationError, match="default maximum is 256"):
        analyze_coactivation(activity)
    result = analyze_coactivation(
        activity,
        max_subset=257,
        max_matrix_entries=257 * 257,
        explicit_budget=True,
    )
    assert len(result.neuron_indices) == 257
    with pytest.raises(CoactivationError, match="exceeds budget"):
        analyze_coactivation(
            activity,
            max_subset=256,
            max_matrix_entries=65_536,
            explicit_budget=True,
        )


def test_cross_bank_requests_are_rejected():
    activity = np.zeros((2, 2), dtype=bool)
    with pytest.raises(CoactivationError, match="cross-bank"):
        analyze_coactivation(activity, bank_ids=["layer:0/routed:0", "layer:0/routed:1"])


def test_incremental_accumulator_matches_batch_and_uses_wide_counts():
    accumulator = CoactivationAccumulator([8, 9], bank_id="layer:1/anchor")
    accumulator.update(np.array([[1, 1], [1, 0]], dtype=bool))
    accumulator.update(np.array([[0, 1]], dtype=bool))
    result = accumulator.result()
    assert result.N == 3
    assert result.n_i == (2, 2)
    assert result.n_ij == ((2, 1), (1, 2))

    # Directly exercise counts beyond int32 without allocating billions of rows.
    result = analyze_coactivation(np.array([[1, 1]], dtype=bool))
    huge = CoactivationAccumulator([0, 1])
    huge._N = (1 << 31) + 17
    huge._n_i[:] = [(1 << 31) + 11, (1 << 31) + 5]
    huge._n_ij[:] = [[(1 << 31) + 11, (1 << 31) + 3], [(1 << 31) + 3, (1 << 31) + 5]]
    huge_result = huge.result()
    assert huge_result.N == (1 << 31) + 17
    assert huge_result.n_ij[0][1] == (1 << 31) + 3
    assert huge_result.pair(0, 1).N == (1 << 31) + 17
    assert result.N == 1


def test_activity_requires_boolean_matrix_and_indices_are_checked():
    with pytest.raises(CoactivationError, match="boolean dtype"):
        analyze_coactivation(np.array([[0, 1]], dtype=np.int32))
    with pytest.raises(CoactivationError, match="outside"):
        analyze_coactivation(np.zeros((2, 2), dtype=bool), neuron_indices=[2])
