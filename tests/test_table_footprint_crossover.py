"""Tests for Lane K: Table footprint crossover (T074)."""
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
RUN_JSON = REPO_ROOT / f"build/category12/{CAMPAIGN_ID}/runs/T074_run.json"
SUMMARY_MD = REPO_ROOT / f"experiments/category12/{CAMPAIGN_ID}/summaries/T074.md"
MANIFEST_JSON = REPO_ROOT / f"experiments/category12/{CAMPAIGN_ID}/campaign_manifest.json"


def test_t074_artifacts_exist():
    assert SUMMARY_MD.is_file(), f"Missing {SUMMARY_MD}"
    assert MANIFEST_JSON.is_file(), f"Missing {MANIFEST_JSON}"
    if not RUN_JSON.is_file():
        pytest.skip(f"Build runs artifact not present: {RUN_JSON}")
    assert RUN_JSON.is_file(), f"Missing {RUN_JSON}"


def test_t074_run_results_content():
    if not RUN_JSON.is_file():
        pytest.skip(f"Build runs artifact not present: {RUN_JSON}")
    runs = json.loads(RUN_JSON.read_text(encoding="utf-8"))
    assert len(runs) == 3
    arms = {r["arm_id"]: r for r in runs}
    assert "direct_flash_tables" in arms
    assert "ram_resident_tables" in arms
    assert "interpolated_tables" in arms

    # Check primary metrics
    fla = arms["direct_flash_tables"]
    ram = arms["ram_resident_tables"]
    inp = arms["interpolated_tables"]

    assert fla["status"] == "completed"
    assert ram["status"] == "completed"
    assert inp["status"] == "completed"

    # Direct flash accuracy vs interpolated
    assert fla["primary_metric_value"] == pytest.approx(0.8045, rel=1e-3)
    assert ram["primary_metric_value"] == pytest.approx(0.8045, rel=1e-3)

    # Hardware cycles: Flash is ~376 cycles/lookup, Interp is ~1839 cycles/lookup
    fla_cyc = fla["details"]["hardware_cycles_per_1024_lookups"]
    inp_cyc = inp["details"]["hardware_cycles_per_1024_lookups"]
    assert inp_cyc > 3.0 * fla_cyc, "Interpolation must be significantly slower than direct flash reads (Idea I108)"


def test_t074_manifest_entry():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    exps = manifest.get("experiments", manifest)
    t074 = exps["T074"]
    assert t074["state"] == "completed"
    assert t074["outcome"] == "superior"
    assert t074["lane"] == "K"
    assert len(t074["executed_arms"]) == 3
