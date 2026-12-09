"""Hypothesis-gated residual direction steering at explicit sites and positions (R20) [host]."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.ffn_observatory.research.hypotheses import require_committed_hypothesis

SWEEP_VERSION = "r20-steering-sweep-v1"


@dataclass(frozen=True)
class SteeringSite:
    site_id: str
    module: object
    positions: tuple[int, ...]


def _apply_site_hook(module, direction: np.ndarray, positions: tuple[int, ...], alpha: float):
    """Install a residual-output hook; explicit positions are indexed on the penultimate axis."""
    import torch

    def steer(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim < 2:
            raise ValueError("residual site must return a tensor with a position axis")
        if output.shape[-1] != len(direction):
            raise ValueError("saved direction width does not match residual site width")
        if any(position >= output.shape[-2] for position in positions):
            raise ValueError("requested position is outside residual sequence")
        if alpha == 0:
            return output
        delta = torch.as_tensor(direction, dtype=output.dtype, device=output.device) * alpha
        changed = output.clone()
        changed[..., list(positions), :] = changed[..., list(positions), :] + delta
        return changed
    return module.register_forward_hook(steer)


def run_steering_sweep(
    model,
    *,
    direction,
    sites: Sequence[SteeringSite],
    scales: Sequence[float],
    forward: Callable[[], object],
    repository_root: Path,
    hypothesis_path: str,
    selection_evaluator: Callable[[object], dict] | None = None,
) -> dict:
    """Run an explicit scale grid, checking a committed hypothesis before any forward pass.

    ``forward`` must produce the baseline and steered selection-compatible output. The evaluator is
    optional for synthetic/unit use; claimed selection outcomes require explicitly supplied scoring.
    """
    vector = np.asarray(direction, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("direction must be a finite nonempty vector")
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("direction must have nonzero norm")
    if not sites:
        raise ValueError("at least one explicit residual site is required")
    identifiers = [site.site_id for site in sites]
    if any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("site IDs must be nonempty and unique")
    if any(not site.positions or any(isinstance(p, bool) or p < 0 for p in site.positions) for site in sites):
        raise ValueError("each site needs explicit nonnegative positions")
    for site in sites:
        if len(set(site.positions)) != len(site.positions):
            raise ValueError("site positions must be unique")
    grid = tuple(float(value) for value in scales)
    if not grid or any(not np.isfinite(value) for value in grid) or 0.0 not in grid:
        raise ValueError("predeclared finite scale grid must include alpha=0 control")
    if len(set(grid)) != len(grid):
        raise ValueError("scale grid must not contain duplicates")
    # Refuse launch before model execution if provenance is not committed and byte-matching.
    stamp = require_committed_hypothesis(Path(repository_root), hypothesis_path)
    baseline = forward()
    results = []
    for alpha in grid:
        handles = []
        try:
            handles = [_apply_site_hook(site.module, vector, site.positions, alpha) for site in sites]
            output = forward()
        finally:
            for handle in reversed(handles):
                handle.remove()
        # Strong identity control: exact tensor equality, without dtype conversion or tolerance.
        if alpha == 0:
            import torch
            if isinstance(baseline, torch.Tensor) and isinstance(output, torch.Tensor):
                if not torch.equal(baseline, output):
                    raise AssertionError("alpha=0 output is not bit-exact with baseline")
            elif output != baseline:
                raise AssertionError("alpha=0 output differs from baseline")
        evaluation = None if selection_evaluator is None else selection_evaluator(output)
        results.append({"alpha": alpha, "norm_relative_scale": alpha * norm,
                        "selection_evaluation": evaluation})
    return {"version": SWEEP_VERSION, "hypothesis": {
                "status": stamp.status, "path": stamp.relative_path, "head_commit": stamp.head_commit,
                "committed_blob_sha": stamp.committed_blob_sha, "working_blob_sha": stamp.working_blob_sha},
            "sites": [{"site_id": s.site_id, "positions": list(s.positions)} for s in sites],
            "direction_norm": norm, "scale_grid": list(grid), "alpha_zero_exact": True,
            "evaluation_scope": "selection_only" if selection_evaluator else "not_evaluated",
            "results": results, "measurement_label": "[host]"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypothesis", required=True, help="committed hypothesis.md path relative to repository")
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--direction", type=Path, required=True, help="JSON array of direction coordinates")
    parser.add_argument("--scales", type=float, nargs="+", required=True)
    parser.add_argument("--site", action="append", required=True, metavar="ID:MODULE:POSITIONS",
                        help="Python execution is library-driven; CLI validates provenance/spec only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # Validate the experiment gate before writing/launching. The model adapter is intentionally a library API.
    stamp = require_committed_hypothesis(args.repository, args.hypothesis)
    scales = [float(value) for value in args.scales]
    if 0.0 not in scales or len(set(scales)) != len(scales):
        parser.error("--scales must be unique and include 0")
    payload = {"version": SWEEP_VERSION, "hypothesis": stamp.__dict__, "scale_grid": scales,
               "site_specs": args.site, "execution_scope": "library runner required",
               "measurement_label": "[host]"}
    args.output.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps({"output": str(args.output), "version": SWEEP_VERSION, "status": "spec_saved_not_run"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
