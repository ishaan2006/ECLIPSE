"""Bounded token-frame playback for captured FFN Observatory samples.

Frame sources may be backed by indexed trace shards or an in-memory fixture.  A
source implements ``read_frame(sample_id, bank_id, position)`` and returns a
mapping, or ``None`` when that frame was not captured.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol


@dataclass(frozen=True)
class PlaybackCaptureConfig:
    """Configuration and budget caps for playback trace collection."""

    sample_ids: tuple[str, ...] = ()
    bank_ids: tuple[str, ...] = ()
    max_samples: int = 10
    max_tokens: int = 512
    max_bytes: int = 10 * 1024 * 1024


class PlaybackCaptureRecorder:
    """Record playback trace frames for selected samples and banks.

    Captures every eligible hidden channel, including zeros. Enforces
    sample, token, and byte caps before collection.
    """

    def __init__(self, config: PlaybackCaptureConfig | None = None) -> None:
        self.config = config or PlaybackCaptureConfig()
        self.samples: dict[str, dict[str, Any]] = {}
        self.frames_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._approx_bytes = 0

    def register_sample(
        self,
        sample_id: str,
        token_ids: Sequence[int],
        target_token_ids: Sequence[int] | None = None,
    ) -> bool:
        if self.config.sample_ids and sample_id not in self.config.sample_ids:
            return False
        if sample_id not in self.samples and len(self.samples) >= self.config.max_samples:
            return False
        self.samples[sample_id] = {
            "sample_id": sample_id,
            "token_ids": list(token_ids),
            "target_token_ids": list(target_token_ids) if target_token_ids is not None else None,
        }
        return True

    def record_frame(
        self,
        *,
        sample_id: str,
        bank_id: str,
        position: int,
        values: Sequence[float],
        selected_mask: Sequence[bool] | None = None,
        expert_choice: int | None = None,
        observation_mask: bool = True,
        routed: bool = True,
        invocation: int | None = None,
        phase: str | None = None,
        source_position: int | None = None,
        complete: bool = True,
    ) -> bool:
        if self.config.sample_ids and sample_id not in self.config.sample_ids:
            return False
        if self.config.bank_ids and bank_id not in self.config.bank_ids:
            return False
        if position >= self.config.max_tokens:
            return False
        if sample_id not in self.samples:
            return False
        frame_bytes = len(values) * 8 + 64
        if self._approx_bytes + frame_bytes > self.config.max_bytes:
            return False

        key = (sample_id, bank_id, position)
        self.frames_by_key[key] = {
            "values": [float(v) for v in values],
            "selected_mask": list(selected_mask) if selected_mask is not None else [True] * len(values),
            "expert_choice": expert_choice,
            "observation_mask": observation_mask,
            "routed": routed,
            "invocation": invocation,
            "phase": phase,
            "source_position": source_position,
            "complete": complete,
            "captured": True,
        }
        self._approx_bytes += frame_bytes
        return True

    def read_frame(self, sample_id: str, bank_id: str, position: int) -> Mapping[str, Any] | None:
        return self.frames_by_key.get((sample_id, bank_id, position))

    def to_dict(self) -> dict[str, Any]:
        frames_list = []
        for (sid, bid, pos), frame in self.frames_by_key.items():
            frames_list.append({"sample_id": sid, "bank_id": bid, "position": pos, **frame})
        return {
            "schema_version": 1,
            "samples": self.samples,
            "frames": frames_list,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], config: PlaybackCaptureConfig | None = None) -> PlaybackCaptureRecorder:
        recorder = cls(config)
        recorder.samples = dict(data.get("samples", {}))
        for item in data.get("frames", []):
            sid = item["sample_id"]
            bid = item["bank_id"]
            pos = int(item["position"])
            frame_data = {k: v for k, v in item.items() if k not in ("sample_id", "bank_id", "position")}
            recorder.frames_by_key[(sid, bid, pos)] = frame_data
        return recorder


class FrameSource(Protocol):
    def read_frame(self, sample_id: str, bank_id: str, position: int) -> Mapping[str, Any] | None: ...


class NeuronStatus(StrEnum):
    ACTIVE = "active"
    SELECTED_ZERO = "selected-zero"
    UNROUTED = "unrouted"
    UNCAPTURED = "uncaptured"


@dataclass(frozen=True, slots=True)
class PlaybackFrame:
    """One causal observation at logical input position ``t``."""

    position: int
    token_id: int
    predicted_next_token_id: int | None
    expert_choice: int | None
    observation_mask: bool
    neuron_values: tuple[float | None, ...]
    cumulative_activation_counts: tuple[int | None, ...]
    neuron_statuses: tuple[NeuronStatus, ...]
    invocation: int | None = None
    phase: str | None = None
    source_position: int | None = None
    complete: bool = True


class PlaybackReader:
    """Read sample frames with an LRU cache bounded by ``max_cached_frames``.

    The source record contains ``token_ids`` and optionally ``target_token_ids``.
    A bank frame contains ``values`` plus optional ``selected_mask``,
    ``expert_choice``, ``observation_mask``, ``routed``, ``complete`` and
    invocation metadata.  Cumulative counts include captured complete frames
    from position zero through the requested position; they count nonzero,
    selected values only.
    """

    def __init__(
        self,
        source: FrameSource,
        samples: Mapping[str, Mapping[str, Any]],
        *,
        max_cached_frames: int = 32,
    ) -> None:
        if max_cached_frames < 1:
            raise ValueError("max_cached_frames must be positive")
        self.source = source
        self.samples = samples
        self.max_cached_frames = max_cached_frames
        self._cache: OrderedDict[tuple[str, str, int], PlaybackFrame] = OrderedDict()

    @property
    def cached_frame_count(self) -> int:
        return len(self._cache)

    def frame(self, sample_id: str, bank_id: str, position: int) -> PlaybackFrame:
        key = (sample_id, bank_id, position)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        sample = self.samples[sample_id]
        tokens = sample["token_ids"]
        if not 0 <= position < len(tokens):
            raise IndexError(f"position {position} outside sample {sample_id!r}")
        record = self.source.read_frame(sample_id, bank_id, position)
        result = self._build_frame(sample_id, bank_id, position, sample, record)
        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cached_frames:
            self._cache.popitem(last=False)
        return result

    def frames(self, sample_id: str, bank_id: str, *, start: int = 0, limit: int = 32) -> tuple[PlaybackFrame, ...]:
        if start < 0 or limit < 0:
            raise ValueError("start and limit must be non-negative")
        end = min(start + limit, len(self.samples[sample_id]["token_ids"]))
        return tuple(self.frame(sample_id, bank_id, p) for p in range(start, end))

    def _build_frame(
        self, sample_id: str, bank_id: str, position: int,
        sample: Mapping[str, Any], record: Mapping[str, Any] | None,
    ) -> PlaybackFrame:
        tokens: Sequence[int] = sample["token_ids"]
        targets = sample.get("target_token_ids")
        target = int(targets[position]) if targets is not None and position < len(targets) else (
            int(tokens[position + 1]) if position + 1 < len(tokens) else None
        )
        if record is None or not bool(record.get("captured", True)):
            return PlaybackFrame(position, int(tokens[position]), target, None, False, (), (), (), complete=False)

        values_raw = record.get("values")
        if values_raw is None:
            return PlaybackFrame(position, int(tokens[position]), target, record.get("expert_choice"),
                                 bool(record.get("observation_mask", False)), (), (), (),
                                 record.get("invocation"), record.get("phase"), record.get("source_position"), False)
        values = tuple(float(v) for v in values_raw)
        selected_raw = record.get("selected_mask", [True] * len(values))
        selected = tuple(bool(v) for v in selected_raw)
        if len(selected) != len(values):
            raise ValueError("selected_mask and values must have equal lengths")
        observed = bool(record.get("observation_mask", True))
        routed = bool(record.get("routed", True))
        complete = bool(record.get("complete", True))

        # Accumulate from the beginning so seeking directly to t has the same
        # result as stepping through every preceding complete frame.
        counts = [0] * len(values)
        prefix_complete = True
        for prior in range(position + 1):
            prior_record = record if prior == position else self.source.read_frame(sample_id, bank_id, prior)
            if prior_record is None or not prior_record.get("captured", True) or not prior_record.get("complete", True):
                prefix_complete = False
                continue
            prior_values = prior_record.get("values")
            if prior_values is None:
                prefix_complete = False
                continue
            prior_selected = prior_record.get("selected_mask", [True] * len(prior_values))
            if len(prior_values) != len(counts) or len(prior_selected) != len(counts):
                raise ValueError("bank width must be consistent across complete frames")
            if not prior_record.get("observation_mask", True) or not prior_record.get("routed", True):
                continue
            for i, (value, is_selected) in enumerate(zip(prior_values, prior_selected, strict=True)):
                if is_selected and float(value) != 0.0:
                    counts[i] += 1

        statuses = tuple(
            NeuronStatus.UNCAPTURED if not prefix_complete or not complete else
            NeuronStatus.UNROUTED if not routed else
            NeuronStatus.ACTIVE if observed and selected[i] and values[i] != 0.0 else
            NeuronStatus.SELECTED_ZERO if observed and selected[i] else
            NeuronStatus.UNCAPTURED
            for i in range(len(values))
        )
        return PlaybackFrame(
            position=position, token_id=int(tokens[position]), predicted_next_token_id=target,
            expert_choice=record.get("expert_choice"), observation_mask=observed,
            neuron_values=values, cumulative_activation_counts=tuple(counts), neuron_statuses=statuses,
            invocation=record.get("invocation"), phase=record.get("phase"),
            source_position=record.get("source_position"), complete=complete and prefix_complete,
        )
