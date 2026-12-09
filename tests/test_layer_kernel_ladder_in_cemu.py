"""P4-T10.2 emulator check: the three layer-kernel variants are bit-exact on the 14 layer shapes (marker: emulator).

Runs the real builds in headless CEmu on the stand-in ROM. Every layer's accumulator hash must match the host hash in
build/P4-T10/layer_shape_table.h (shape_mism = 0). The negative control (one accumulator bit flipped per layer) must be
rejected on every shape (shape_mism = 14).
"""
import importlib.util
import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPOSITORY_ROOT / "experiments/E010_cost_based_kernel_selection/source/run_layer_kernel_ladder_in_cemu.py"
LAYER_SHAPE_TABLE_PATH = REPOSITORY_ROOT / "build/P4-T10/layer_shape_table.h"
NUMBER_OF_LAYER_SHAPES = 14

pytestmark = pytest.mark.emulator


def load_runner_module():
    specification = importlib.util.spec_from_file_location("run_layer_kernel_ladder_in_cemu", RUNNER_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.mark.parametrize("variant", ["plain", "zero_point", "mlt"])
def test_layer_kernel_variant_matches_host_hashes_on_all_shapes(variant):
    if not (DEFAULT_CEMU_HEADLESS_PATH.is_file() and LAYER_SHAPE_TABLE_PATH.is_file()):
        pytest.skip("needs cemu-headless and build/P4-T10 (run make_layer_shapes_appvars.py first)")
    runner = load_runner_module()
    raw_path = runner.run_variant_in_cemu(variant, negative_control=False)
    entries = json.loads(raw_path.read_text())["entries"]
    assert entries["shape_mism"] == 0
    assert entries["ovh_cycles"] > 0


def test_negative_control_is_rejected_on_every_shape():
    if not (DEFAULT_CEMU_HEADLESS_PATH.is_file() and LAYER_SHAPE_TABLE_PATH.is_file()):
        pytest.skip("needs cemu-headless and build/P4-T10 (run make_layer_shapes_appvars.py first)")
    runner = load_runner_module()
    raw_path = runner.run_variant_in_cemu("plain", negative_control=True)
    entries = json.loads(raw_path.read_text())["entries"]
    assert entries["shape_mism"] == NUMBER_OF_LAYER_SHAPES
