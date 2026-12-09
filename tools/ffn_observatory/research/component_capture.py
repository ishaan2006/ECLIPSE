"""Shared mechanistic-interpretability capture layer: residual component sites, capture contexts, budgets.

This is the single hook/capture mechanism for research features that need per-component residual increments
(R10 logit attribution now; R11, R12, R13, R15-R17, R19-R21, R23 later). It uses ordinary PyTorch forward hooks,
the same mechanism as ``tools/ffn_observatory/interventions.py``, and reuses that module's state digest.

Concepts
- ``ComponentSite``: a named residual increment (embedding, per-layer embedding, sequence mixer, routed FFN) with the
  module whose output is captured and a capture mode. Only real sites are registered; nothing is faked.
- ``ComponentRegistry``: the sites one architecture really exposes, plus explicit ``unsupported_sites`` with a reason.
  ``require(site_id)`` fails closed (``UnsupportedComponentSiteError``) for unknown, unsupported or absent sites.
- ``component_capture(...)``: a context manager that installs hooks, forces eval/no-grad, and on exit removes every
  hook, restores training flags and RNG state, and verifies the model state digest is unchanged.
- ``ComponentTrace``: the captured tensors. ``require(site_id)`` raises when a site was not captured, so a missing
  capture is never confused with a captured zero.
- Byte budgets: every captured tensor is charged before it is stored; exceeding the budget raises
  ``TraceBudgetExceededError`` and nothing from that tensor is kept.

Capture never changes model outputs or RNG state. Capture is not a causal intervention; interventions stay in
``tools/ffn_observatory/interventions.py``.
"""

from __future__ import annotations

import hashlib
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

CAPTURE_MODULE_OUTPUT = "module_output"
"""The captured increment is the hooked module's output (e.g. the embedding table or a layer-embedding projection)."""

CAPTURE_RESIDUAL_DELTA = "residual_delta"
"""The hooked module is residual (returns input + delta); the increment is output minus input."""

SITE_KIND_EMBEDDING = "embedding"
SITE_KIND_LAYER_EMBEDDING = "layer_embedding"
SITE_KIND_RECURRENT_MIXER = "recurrent_mixer"
SITE_KIND_ATTENTION_MIXER = "attention_mixer"
SITE_KIND_ROUTED_FFN = "routed_ffn"
SITE_KIND_FINAL_NORM = "final_norm"

STAGE3_ARCHITECTURE_ID = "stage3-sequence-residual-v1"
FINAL_NORM_SITE_ID = "final_norm"
DEFAULT_TRACE_BYTE_BUDGET = 64 * 1024 * 1024


class UnsupportedComponentSiteError(ValueError):
    """Requested site is unknown, unsupported by this architecture, or absent from this model."""


class UnsupportedArchitectureError(ValueError):
    """The model has no declared component registry; capture refuses to guess its structure."""


class TraceBudgetExceededError(RuntimeError):
    """Capturing the next tensor would exceed the configured trace byte budget."""


class ComponentNotCapturedError(KeyError):
    """A site was not requested in this capture, so no value (not even zero) exists for it."""


class ComponentCaptureError(RuntimeError):
    """Capture was misused (nested contexts, a site fired twice, or the model state changed)."""


@dataclass(frozen=True, eq=False)
class ComponentSite:
    site_id: str
    kind: str
    layer_index: int | None
    module: nn.Module
    capture_mode: str


@dataclass(frozen=True, eq=False)
class HeadPlan:
    """Final-norm and output-head modules needed for exact logit decomposition (see logit_attribution.py)."""

    final_norm: nn.Module
    class_head: nn.Module | None
    token_head: nn.Module | None
    dense_head: nn.Module | None
    copy_gate: nn.Module | None
    copy_operator_scalar: float


@dataclass(frozen=True, eq=False)
class ComponentRegistry:
    architecture_id: str
    sites: Mapping[str, ComponentSite]
    unsupported_sites: Mapping[str, str]
    head: HeadPlan

    def require(self, site_id: str) -> ComponentSite:
        """Return a capturable site or raise with an actionable reason. Never returns a placeholder."""
        if site_id in self.sites:
            return self.sites[site_id]
        if site_id in self.unsupported_sites:
            raise UnsupportedComponentSiteError(
                f"component site {site_id!r} is not available for architecture {self.architecture_id!r}: "
                f"{self.unsupported_sites[site_id]}. Supported sites: {sorted(self.sites)}"
            )
        raise UnsupportedComponentSiteError(
            f"unknown component site {site_id!r} for architecture {self.architecture_id!r}. "
            f"Supported sites: {sorted(self.sites)}"
        )

    def capturable_site_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.sites))


@dataclass
class ComponentTrace:
    """Tensors captured inside one ``component_capture`` context. Filled only while the context is open."""

    requested_site_ids: tuple[str, ...]
    byte_budget: int
    increments: dict[str, torch.Tensor] = field(default_factory=dict)
    final_residual: torch.Tensor | None = None
    final_norm_output: torch.Tensor | None = None
    bytes_captured: int = 0
    closed: bool = False

    def has(self, site_id: str) -> bool:
        return site_id in self.increments

    def require(self, site_id: str) -> torch.Tensor:
        if site_id not in self.increments:
            raise ComponentNotCapturedError(
                f"site {site_id!r} was not captured (requested: {list(self.requested_site_ids)}); "
                "a missing capture is not a zero value"
            )
        return self.increments[site_id]

    def charge(self, nbytes: int, site_id: str) -> None:
        if self.closed:
            raise ComponentCaptureError("cannot record into a closed component trace")
        if self.bytes_captured + nbytes > self.byte_budget:
            raise TraceBudgetExceededError(
                f"capturing {site_id!r} needs {nbytes} bytes; {self.bytes_captured} already captured and the "
                f"budget is {self.byte_budget} bytes"
            )
        self.bytes_captured += nbytes


_ACTIVE_CAPTURE_MODELS: weakref.WeakSet = weakref.WeakSet()


def _state_digest(model: nn.Module) -> str:
    """Hash parameters and buffers. Same contract as interventions.model_state_digest, but handles 0-dim buffers.

    interventions.model_state_digest fails on 0-dim buffers such as the Stage 3 ``frozen_shift`` scalar, so capture
    uses this helper instead. Fixing that helper belongs to the interventions module owner.
    """
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def build_stage3_component_registry(model: object) -> ComponentRegistry:
    """Declare the real component sites of a ``Stage3LanguageModel``. Unknown model types fail closed."""
    from train.stage3_model import Stage3LanguageModel

    if not isinstance(model, Stage3LanguageModel):
        raise UnsupportedArchitectureError(
            f"no component registry for {type(model).__name__}; R10 capture supports Stage3LanguageModel only"
        )
    config = model.config
    sites: dict[str, ComponentSite] = {
        "embedding": ComponentSite(
            "embedding", SITE_KIND_EMBEDDING, None, model.token_embedding, CAPTURE_MODULE_OUTPUT
        )
    }
    unsupported: dict[str, str] = {}
    for layer_index, layer_type in enumerate(config.layer_types):
        if model.layer_emb_proj is not None:
            sites[f"layer:{layer_index}/layer_embedding"] = ComponentSite(
                f"layer:{layer_index}/layer_embedding",
                SITE_KIND_LAYER_EMBEDDING,
                layer_index,
                model.layer_emb_proj[layer_index],
                CAPTURE_MODULE_OUTPUT,
            )
        mixer_kind = SITE_KIND_RECURRENT_MIXER if layer_type == "mingru" else SITE_KIND_ATTENTION_MIXER
        sites[f"layer:{layer_index}/mixer"] = ComponentSite(
            f"layer:{layer_index}/mixer",
            mixer_kind,
            layer_index,
            model.sequence_mixers[layer_index],
            CAPTURE_RESIDUAL_DELTA,
        )
        sites[f"layer:{layer_index}/ffn"] = ComponentSite(
            f"layer:{layer_index}/ffn",
            SITE_KIND_ROUTED_FFN,
            layer_index,
            model.mlps[layer_index],
            CAPTURE_RESIDUAL_DELTA,
        )
        if layer_type == "attn":
            unsupported[f"layer:{layer_index}/attention_head"] = (
                "Stage3 attention is one causal window with a single kv_dim projection and no head split before "
                "o_proj; there is no per-head component to capture"
            )
            unsupported[f"layer:{layer_index}/attention_weights"] = (
                "attention weight matrices are O(T^2) and are not captured by the R10 component layer"
            )
        else:
            unsupported[f"layer:{layer_index}/recurrent_state_per_timestep"] = (
                "the minGRU enters the residual only as its stacked increment; per-timestep state is not a site"
            )
    if config.use_copy_operator:
        unsupported["copy_operator"] = (
            "the copy operator is a logit-level term, not a residual increment; read it through logit attribution"
        )
    else:
        unsupported["copy_operator"] = "absent: this model has no copy operator (use_copy_operator is False)"
    if config.class_factored_head:
        unsupported["head/dense"] = "absent: this model uses the class-factored head (class and token parts)"
    else:
        unsupported["head/class"] = "absent: this model uses a dense head"
        unsupported["head/token"] = "absent: this model uses a dense head"
    head = HeadPlan(
        final_norm=model.final_norm,
        class_head=model.class_head,
        token_head=model.token_head,
        dense_head=model.dense_head,
        copy_gate=model.copy_gate,
        copy_operator_scalar=float(config.copy_operator_scalar),
    )
    return ComponentRegistry(
        architecture_id=STAGE3_ARCHITECTURE_ID, sites=sites, unsupported_sites=unsupported, head=head
    )


def _select_site_ids(registry: ComponentRegistry, site_ids: Sequence[str] | None) -> tuple[str, ...]:
    """Validate requested increment sites. The final norm pair is always captured and is not selectable."""
    if site_ids is None:
        return registry.capturable_site_ids()
    chosen = tuple(dict.fromkeys(site_ids))
    if not chosen:
        raise ValueError("site_ids must name at least one site (or be None for every capturable site)")
    for site_id in chosen:
        if site_id == FINAL_NORM_SITE_ID:
            raise UnsupportedComponentSiteError(
                "'final_norm' is always captured with every capture context; do not request it as a site"
            )
        registry.require(site_id)
    return chosen


def _rng_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        snapshot["cuda"] = torch.cuda.get_rng_state_all()
    return snapshot


def _rng_restore(snapshot: dict[str, Any]) -> None:
    torch.set_rng_state(snapshot["cpu"])
    if "cuda" in snapshot:
        torch.cuda.set_rng_state_all(snapshot["cuda"])


@contextmanager
def component_capture(
    model: nn.Module,
    registry: ComponentRegistry,
    *,
    site_ids: Sequence[str] | None = None,
    byte_budget: int = DEFAULT_TRACE_BYTE_BUDGET,
    verify_model_state: bool = True,
) -> Iterator[ComponentTrace]:
    """Capture residual increments for one forward pass. Restores model mode, hooks and RNG on every exit.

    The final-norm input and output are always captured because logit decomposition needs them. The caller runs
    the forward pass inside the ``with`` block; a second forward inside the same block is refused.
    """
    if byte_budget <= 0:
        raise ValueError("byte_budget must be positive")
    if model in _ACTIVE_CAPTURE_MODELS:
        raise ComponentCaptureError("a component capture is already open on this model; nesting is refused")
    chosen = _select_site_ids(registry, site_ids)
    trace = ComponentTrace(requested_site_ids=chosen, byte_budget=int(byte_budget))
    before_digest = _state_digest(model) if verify_model_state else None
    training_flags = {module: module.training for module in model.modules()}
    rng_before = _rng_snapshot()
    handles: list[torch.utils.hooks.RemovableHandle] = []
    _ACTIVE_CAPTURE_MODELS.add(model)
    completed = False
    try:
        model.eval()
        for site_id in chosen:
            handles.extend(_install_site_hooks(registry.sites[site_id], trace))
        handles.append(registry.head.final_norm.register_forward_hook(_final_norm_hook(trace)))
        with torch.no_grad():
            yield trace
        completed = True
    finally:
        for handle in reversed(handles):
            handle.remove()
        for module, was_training in training_flags.items():
            module.training = was_training
        _rng_restore(rng_before)
        trace.closed = True
        _ACTIVE_CAPTURE_MODELS.discard(model)
    if completed and verify_model_state and _state_digest(model) != before_digest:
        raise ComponentCaptureError("model parameters or buffers changed during component capture")


def _install_site_hooks(site: ComponentSite, trace: ComponentTrace) -> list[torch.utils.hooks.RemovableHandle]:
    if site.capture_mode == CAPTURE_MODULE_OUTPUT:

        def output_hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            _store_increment(trace, site.site_id, output.detach())

        return [site.module.register_forward_hook(output_hook)]
    if site.capture_mode == CAPTURE_RESIDUAL_DELTA:
        pending: dict[str, torch.Tensor] = {}

        def input_hook(_module: nn.Module, inputs: tuple) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise ComponentCaptureError(f"site {site.site_id!r} expected a tensor input")
            pending["input"] = inputs[0].detach()

        def delta_hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            if "input" not in pending:
                raise ComponentCaptureError(f"site {site.site_id!r} produced output without an input")
            delta = output.detach() - pending.pop("input")
            _store_increment(trace, site.site_id, delta)

        return [site.module.register_forward_pre_hook(input_hook), site.module.register_forward_hook(delta_hook)]
    raise ComponentCaptureError(f"unknown capture mode {site.capture_mode!r} for {site.site_id!r}")


def _store_increment(trace: ComponentTrace, site_id: str, tensor: torch.Tensor) -> None:
    if site_id in trace.increments:
        raise ComponentCaptureError(
            f"site {site_id!r} fired twice in one capture context; open a new context per forward pass"
        )
    trace.charge(_tensor_bytes(tensor), site_id)
    trace.increments[site_id] = tensor


def _final_norm_hook(trace: ComponentTrace):
    def hook(_module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        if trace.final_residual is not None:
            raise ComponentCaptureError("the final norm fired twice in one capture context")
        residual = inputs[0].detach()
        normalised = output.detach()
        trace.charge(_tensor_bytes(residual) + _tensor_bytes(normalised), FINAL_NORM_SITE_ID)
        trace.final_residual = residual
        trace.final_norm_output = normalised

    return hook


def run_with_component_capture(
    model: nn.Module,
    registry: ComponentRegistry,
    token_ids: torch.Tensor,
    *,
    site_ids: Sequence[str] | None = None,
    byte_budget: int = DEFAULT_TRACE_BYTE_BUDGET,
) -> tuple[torch.Tensor, ComponentTrace]:
    """Convenience: one forward pass inside a capture context. Returns (logits, trace)."""
    with component_capture(model, registry, site_ids=site_ids, byte_budget=byte_budget) as trace:
        logits = model(token_ids)
    return logits, trace
