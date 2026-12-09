"""Identity and topology for FFN banks and neurons (contract F01).

A neuron is one hidden channel entering a bank's down projection. Its canonical identity is
(model_fingerprint, layer_index, bank_kind, expert_index, neuron_index). Bank identifiers are
serialized as ``layer:2/routed:1``, ``layer:2/anchor`` or ``layer:2/dense``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

BANK_KIND_ROUTED = "routed"
BANK_KIND_ANCHOR = "anchor"
BANK_KIND_DENSE = "dense"
BANK_KINDS = (BANK_KIND_ROUTED, BANK_KIND_ANCHOR, BANK_KIND_DENSE)


def _require_nonnegative_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")


def serialize_bank_identifier(layer_index: int, bank_kind: str, expert_index: int | None) -> str:
    """Return the canonical bank identifier; expert_index is required for routed banks and forbidden otherwise."""
    _require_nonnegative_integer("layer_index", layer_index)
    if bank_kind == BANK_KIND_ROUTED:
        _require_nonnegative_integer("expert_index", expert_index)
        return f"layer:{layer_index}/routed:{expert_index}"
    if expert_index is not None:
        raise ValueError(f"bank_kind {bank_kind!r} must not carry an expert_index, got {expert_index!r}")
    if bank_kind == BANK_KIND_ANCHOR:
        return f"layer:{layer_index}/anchor"
    if bank_kind == BANK_KIND_DENSE:
        return f"layer:{layer_index}/dense"
    raise ValueError(f"unknown bank_kind {bank_kind!r}; expected one of {BANK_KINDS}")


@dataclass(frozen=True)
class BankTopology:
    """One FFN bank: a set of hidden channels that share one down projection."""

    bank_identifier: str
    layer_index: int
    bank_kind: str
    expert_index: int | None
    neuron_count: int

    def __post_init__(self) -> None:
        expected = serialize_bank_identifier(self.layer_index, self.bank_kind, self.expert_index)
        if self.bank_identifier != expected:
            raise ValueError(f"bank_identifier {self.bank_identifier!r} does not match its fields ({expected!r})")
        _require_nonnegative_integer("neuron_count", self.neuron_count)
        if self.neuron_count == 0:
            raise ValueError(f"bank {self.bank_identifier} must have at least one neuron")

    def to_dict(self) -> dict:
        return {
            "bank_identifier": self.bank_identifier,
            "layer_index": self.layer_index,
            "bank_kind": self.bank_kind,
            "expert_index": self.expert_index,
            "neuron_count": self.neuron_count,
        }


@dataclass(frozen=True)
class ModelTopology:
    """All banks of one model. Every run stores its topology; it is never inferred from tensor shapes later."""

    model_fingerprint: str
    banks: tuple[BankTopology, ...]

    def __post_init__(self) -> None:
        if not self.model_fingerprint:
            raise ValueError("model_fingerprint must be nonempty")
        identifiers = [bank.bank_identifier for bank in self.banks]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("duplicate bank identifiers in topology")
        if not identifiers:
            raise ValueError("topology must contain at least one bank")

    def bank(self, bank_identifier: str) -> BankTopology:
        for candidate in self.banks:
            if candidate.bank_identifier == bank_identifier:
                return candidate
        raise ValueError(f"unknown bank {bank_identifier!r}")

    def layer_indices(self) -> tuple[int, ...]:
        return tuple(sorted({bank.layer_index for bank in self.banks}))

    def routed_banks_for_layer(self, layer_index: int) -> tuple[BankTopology, ...]:
        return tuple(
            bank for bank in self.banks if bank.layer_index == layer_index and bank.bank_kind == BANK_KIND_ROUTED
        )

    def non_routed_banks_for_layer(self, layer_index: int) -> tuple[BankTopology, ...]:
        return tuple(
            bank for bank in self.banks if bank.layer_index == layer_index and bank.bank_kind != BANK_KIND_ROUTED
        )

    def to_dict(self) -> dict:
        return {
            "model_fingerprint": self.model_fingerprint,
            "banks": [bank.to_dict() for bank in self.banks],
        }

    def topology_sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
