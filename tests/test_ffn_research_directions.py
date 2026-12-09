from __future__ import annotations

import subprocess

import numpy as np
import pytest
import torch
from torch import nn

from tools.ffn_observatory.research.directions import check_direction_logits, find_direction
from tools.ffn_observatory.research.steering_sweep import SteeringSite, run_steering_sweep


def planted_fixture():
    rng = np.random.default_rng(42)
    direction = np.array([0.0, 2.0, 0.0, -1.0])
    labels = np.tile(np.array([0, 1]), 20)
    features = rng.normal(0, 0.1, (40, 4)) + labels[:, None] * direction
    return features, labels, direction / np.linalg.norm(direction)


def test_direction_finds_planted_axis_and_checks_disjoint_rows():
    features, labels, planted = planted_fixture()
    report = find_direction(features, labels, seed=9, concentration_k=2)
    assert np.dot(report.direction, planted) > 0.99
    assert report.extraction_rows + report.test_rows == len(labels)
    assert report.extraction_rows == report.test_rows
    # Independent analytic concentration for unperturbed planted vector [0,2,0,-1] is 4/5.
    exact = np.array([0.0, 2.0, 0.0, -1.0])
    expected = np.sort(exact**2)[-2:].sum() / np.sum(exact**2)
    assert report.concentration == pytest.approx(expected, abs=0.01)
    held = labels[20:]
    result = check_direction_logits(report, features[20:], held)
    assert result["test_rows"] == 20
    assert result["difference"] > 1.0


def test_direction_rejects_zero_norm_and_missing_class():
    with pytest.raises(ValueError, match="zero norm"):
        find_direction(np.ones((16, 3)), np.tile([0, 1], 8), seed=0, concentration_k=1)
    with pytest.raises(ValueError, match="both binary labels"):
        find_direction(np.ones((12, 3)), np.zeros(12, dtype=int), seed=0, concentration_k=1)


def test_direction_rejects_nonfinite_and_invalid_concentration():
    x, y, _ = planted_fixture()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        find_direction(x, y, seed=0, concentration_k=1)
    x, y, _ = planted_fixture()
    with pytest.raises(ValueError, match="concentration_k"):
        find_direction(x, y, seed=0, concentration_k=0)


def commit_hypothesis(root):
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.invalid"], check=True)
    (root / "hypothesis.md").write_text("Prediction: steering scale 0 preserves logits exactly.\n")
    subprocess.run(["git", "-C", str(root), "add", "hypothesis.md"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "hypothesis"], check=True)


def test_zero_alpha_is_bit_exact_and_only_selected_positions_change(tmp_path):
    commit_hypothesis(tmp_path)
    model = nn.Module()
    model.site = nn.Identity()
    state = {"x": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])}
    calls = 0
    outputs = []

    def forward():
        nonlocal calls
        calls += 1
        output = model.site(state["x"])
        outputs.append(output.detach().clone())
        return output

    result = run_steering_sweep(model, direction=[1.0, 0.0],
        sites=[SteeringSite("layer0.residual", model.site, (1,))], scales=[0.0, 0.5],
        forward=forward, repository_root=tmp_path, hypothesis_path="hypothesis.md")
    assert result["alpha_zero_exact"] is True
    assert result["evaluation_scope"] == "not_evaluated"
    # Baseline, alpha-zero control, then the steered scale.
    assert calls == 3
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(outputs[2][0], state["x"][0])
    assert torch.equal(outputs[2][2], state["x"][2])
    assert torch.equal(outputs[2][1], state["x"][1] + torch.tensor([0.5, 0.0]))
    assert result["results"][1]["norm_relative_scale"] == pytest.approx(0.5)


def test_steering_refuses_uncommitted_hypothesis_before_forward(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.invalid"], check=True)
    (tmp_path / "base.txt").write_text("base\n")
    (tmp_path / "hypothesis.md").write_text("uncommitted hypothesis\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "base.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "base"], check=True)
    model = nn.Module()
    model.site = nn.Identity()
    called = False

    def forward():
        nonlocal called
        called = True
        return torch.zeros((1, 2))

    with pytest.raises(RuntimeError, match="uncommitted"):
        run_steering_sweep(model, direction=[1.0, 0.0],
            sites=[SteeringSite("residual", model.site, (0,))], scales=[0.0],
            forward=forward, repository_root=tmp_path, hypothesis_path="hypothesis.md")
    assert not called


def test_steering_rejects_scale_grid_without_zero_and_bad_positions(tmp_path):
    commit_hypothesis(tmp_path)
    model = nn.Module()
    model.site = nn.Identity()
    forward = lambda: model.site(torch.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match="include alpha=0"):
        run_steering_sweep(model, direction=[1.0, 0.0], sites=[SteeringSite("r", model.site, (0,))],
            scales=[0.2], forward=forward, repository_root=tmp_path, hypothesis_path="hypothesis.md")
    with pytest.raises(ValueError, match="position"):
        run_steering_sweep(model, direction=[1.0, 0.0], sites=[SteeringSite("r", model.site, (8,))],
            scales=[0.0, 0.2], forward=forward, repository_root=tmp_path, hypothesis_path="hypothesis.md")
