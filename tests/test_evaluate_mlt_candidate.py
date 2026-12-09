"""P4-T03.2: scoring rules of the MLT candidate evaluator (pure function, no emulator run).

The emulator path is exercised by the seed and negative-control runs recorded in experiments/E006_int8_kernel_ladder.
"""

import importlib.util
import json
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
EVALUATOR_PATH = REPOSITORY_ROOT / "experiments/E006_int8_kernel_ladder/source/evaluate_mlt_candidate_in_cemu.py"
MANIFEST_PATH = REPOSITORY_ROOT / "build/P2-T04/manifest.json"


@pytest.fixture(scope="module")
def evaluator_module():
    if not MANIFEST_PATH.is_file():
        pytest.skip("needs build/P2-T04/manifest.json (make_mlp_appvars.py)")
    specification = importlib.util.spec_from_file_location("evaluate_mlt_candidate_in_cemu", EVALUATOR_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def bit_exact_cemu_result(evaluator_module, median_cycles):
    manifest = json.loads(MANIFEST_PATH.read_text())
    return {
        "run_status": "COMPLETE",
        "entries": {
            "golden100_mism": 0,
            "all1000_mism": 0,
            "logits_fnv1a32": manifest["host_fnv1a_32_of_all_logits_bytes"],
            "mlp_inf1_med": median_cycles,
        },
    }


def test_seed_cycles_score_one(evaluator_module):
    metrics = evaluator_module.score_candidate_run(bit_exact_cemu_result(evaluator_module, 2961364))
    assert metrics["combined_score"] == pytest.approx(1.0)
    assert metrics["bit_exact"] is True


def test_faster_bit_exact_candidate_scores_above_one(evaluator_module):
    metrics = evaluator_module.score_candidate_run(bit_exact_cemu_result(evaluator_module, 2_000_000))
    assert metrics["combined_score"] > 1.0
    assert "suspicious_more_than_three_times_seed" not in metrics


def test_more_than_three_times_faster_is_flagged_as_suspicious(evaluator_module):
    metrics = evaluator_module.score_candidate_run(bit_exact_cemu_result(evaluator_module, 900_000))
    assert metrics["suspicious_more_than_three_times_seed"] is True


def test_any_mismatch_scores_zero_even_if_fast(evaluator_module):
    result = bit_exact_cemu_result(evaluator_module, 100_000)
    result["entries"]["all1000_mism"] = 3
    metrics = evaluator_module.score_candidate_run(result)
    assert metrics["combined_score"] == 0.0 and metrics["bit_exact"] is False


def test_wrong_logits_hash_scores_zero(evaluator_module):
    result = bit_exact_cemu_result(evaluator_module, 2961364)
    result["entries"]["logits_fnv1a32"] ^= 1
    assert evaluator_module.score_candidate_run(result)["combined_score"] == 0.0


def test_incomplete_run_scores_zero(evaluator_module):
    metrics = evaluator_module.score_candidate_run({"run_status": "RUNNING", "entries": {}})
    assert metrics["combined_score"] == 0.0
