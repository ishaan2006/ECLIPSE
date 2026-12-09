"""Controlled baseline/intervention/control evaluation for FFN ablations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from tools.ffn_observatory.interventions import InterventionKind, intervention, model_state_digest


@dataclass(frozen=True)
class AblationSpec:
    bank_identifier: str
    kind: InterventionKind
    position_scope: str = "all_valid"
    neuron_index: int | None = None
    expert_index: int | None = None
    target: str = "ffn"

    def validate(self, model: nn.Module | None = None) -> None:
        if not isinstance(self.bank_identifier, str) or not self.bank_identifier:
            raise ValueError("bank_identifier is required")
        parts = self.bank_identifier.split("/")
        if len(parts) != 2 or not parts[0].startswith("layer:"):
            raise ValueError("bank_identifier must look like layer:N/routed:N, layer:N/anchor, or layer:N/dense")
        try:
            if int(parts[0][6:]) < 0:
                raise ValueError("layer index must be nonnegative")
            if parts[1].startswith("routed:") and int(parts[1][7:]) < 0:
                raise ValueError("expert index must be nonnegative")
            if parts[1] not in ("anchor", "dense") and not parts[1].startswith("routed:"):
                raise ValueError("unknown bank kind")
        except ValueError as exc:
            raise ValueError(f"invalid bank_identifier {self.bank_identifier!r}") from exc
        if self.kind not in ("zero_neuron", "zero_hidden", "zero_branch", "force_routing"):
            raise ValueError(f"unsupported intervention kind {self.kind!r}")
        if self.position_scope not in ("all_valid", "explicit_mask"):
            raise ValueError("position_scope must be 'all_valid' or 'explicit_mask'")
        if self.position_scope == "explicit_mask" and model is not None:
            pass  # The concrete mask is supplied to run_ablation and checked against the forward tensor.
        if self.kind in ("zero_neuron", "zero_hidden"):
            if self.neuron_index is None or isinstance(self.neuron_index, bool) or self.neuron_index < 0:
                raise ValueError("neuron interventions require a nonnegative neuron_index")
        elif self.neuron_index is not None:
            raise ValueError("neuron_index is only valid for neuron interventions")
        if self.kind == "force_routing":
            if self.expert_index is None or isinstance(self.expert_index, bool) or self.expert_index < 0:
                raise ValueError("force_routing requires a nonnegative expert_index")
        elif self.bank_identifier.split("/")[1].startswith("routed:"):
            bank_expert = int(parts[1][7:])
            if self.expert_index is not None and self.expert_index != bank_expert:
                raise ValueError("expert_index must match the routed bank")
        elif self.expert_index is not None:
            raise ValueError("expert_index is only valid for routed banks or force_routing")
        if not self.target:
            raise ValueError("target module name must be nonempty")


def run_ablation(
    model: nn.Module,
    ffn: nn.Module,
    inputs: object,
    spec: AblationSpec,
    *,
    run_forward: Callable[[nn.Module, object], object] | None = None,
    position_mask: torch.Tensor | None = None,
    baseline_run_id: str = "baseline",
    intervention_run_id: str = "intervention",
    control_run_id: str = "post-cleanup-control",
    manifest_path: Path | None = None,
) -> dict:
    """Run three comparable forwards, verify model immutability and restored bitwise output."""
    spec.validate(model)
    if (spec.position_scope == "explicit_mask") != (position_mask is not None):
        raise ValueError("explicit_mask scope requires exactly one position_mask")
    forward = run_forward or (lambda module, batch: module(batch))

    def evaluate() -> object:
        with torch.no_grad():
            return forward(model, inputs)

    state_before = model_state_digest(model)
    baseline = evaluate()
    with intervention(
        model,
        ffn,
        bank_identifier=spec.bank_identifier,
        kind=spec.kind,
        neuron_index=spec.neuron_index,
        expert_index=spec.expert_index,
        position_mask=position_mask,
    ):
        intervened = evaluate()
    state_after = model_state_digest(model)
    control = evaluate()
    if state_before != state_after or state_after != model_state_digest(model):
        raise RuntimeError("model state changed across ablation experiment")
    if not _equal_tree(baseline, control):
        raise RuntimeError("post-cleanup control output differs from baseline")
    deltas = _metric_deltas(baseline, intervened)
    manifest = {
        "schema_version": 1,
        "spec": asdict(spec),
        "model_state_sha256_before": state_before,
        "model_state_sha256_after": state_after,
        "run_records": {
            "baseline": baseline_run_id,
            "intervention": intervention_run_id,
            "post_cleanup_control": control_run_id,
        },
        "metric_deltas": deltas,
        "baseline_output_sha256": _tree_digest(baseline),
        "intervention_output_sha256": _tree_digest(intervened),
        "post_cleanup_control_output_sha256": _tree_digest(control),
        "ablated_checkpoint_saved": False,
    }
    if manifest_path is not None:
        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return {"baseline": baseline, "intervention": intervened, "control": control, "manifest": manifest}


def _equal_tree(left: object, right: object) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal_tree(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(_equal_tree(a, b) for a, b in zip(left, right, strict=True))
    return type(left) is type(right) and left == right


def _tree_digest(value: object) -> str:
    digest = hashlib.sha256()
    if isinstance(value, torch.Tensor):
        tensor = value.detach().contiguous().cpu()
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    elif isinstance(value, dict):
        for key in sorted(value):
            digest.update(str(key).encode())
            digest.update(_tree_digest(value[key]).encode())
    elif isinstance(value, (tuple, list)):
        for item in value:
            digest.update(_tree_digest(item).encode())
    else:
        digest.update(repr(value).encode())
    return digest.hexdigest()


def _metric_deltas(baseline: object, intervened: object) -> dict:
    if isinstance(baseline, torch.Tensor) and isinstance(intervened, torch.Tensor):
        if baseline.shape != intervened.shape:
            return {"shape_changed": True}
        delta = intervened.detach().to(torch.float64) - baseline.detach().to(torch.float64)
        return {
            "changed_element_count": int(torch.count_nonzero(delta).item()),
            "absolute_sum": float(delta.abs().sum().item()),
            "maximum_absolute_delta": float(delta.abs().max().item()) if delta.numel() else 0.0,
        }
    return {"outputs_equal": _equal_tree(baseline, intervened)}
