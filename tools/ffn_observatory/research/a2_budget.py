"""F105: session budget checks and repository-relative write-path policy.

Units. Wall-clock is elapsed session time, measured by this process's monotonic clock. Compute is measured
CPU or GPU seconds, recorded per device; a device that was never measured is unknown (None), never 0.0. Monetary cost
is not tracked (the project spends no money), so it is reported as unknown.

Caps. start_experiment refuses to start a new experiment once the wall-clock cap has passed or the experiment count
is reached; each refusal is counted, and experiments_exceeded is True once any refusal happened. record_compute
refuses work that would pass the compute cap. Refusals raise; they never discard committed results.

Nested jobs. A child job passes parent_job_id and is excluded from the totals, because its time is already inside the
parent job's measured seconds. Repeating a job_id raises instead of counting it twice.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_COMPUTE_DEVICES = ("cpu", "gpu")


@dataclass
class SessionBudget:
    wall_clock_seconds: float
    compute_units: float
    max_experiments: int
    repository_root: Path
    started_at: float = field(default_factory=time.monotonic)
    compute_used_by_device: dict[str, float] = field(default_factory=dict)
    experiments_started: int = 0
    experiment_attempts_refused: int = 0
    job_records: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.wall_clock_seconds <= 0 or self.compute_units <= 0 or self.max_experiments <= 0:
            raise ValueError("wall-clock, compute, and experiment budgets must be positive")
        self.repository_root = Path(self.repository_root).resolve()

    def _total_compute_used(self) -> float | None:
        if not self.compute_used_by_device:
            return None
        return sum(self.compute_used_by_device.values())

    def start_experiment(self, *, now: float | None = None) -> None:
        now_seconds = time.monotonic() if now is None else now
        if now_seconds - self.started_at > self.wall_clock_seconds:
            self.experiment_attempts_refused += 1
            raise RuntimeError("wall-clock cap reached; no new experiment may start")
        if self.experiments_started >= self.max_experiments:
            self.experiment_attempts_refused += 1
            raise RuntimeError("maximum experiment count reached")
        self.experiments_started += 1

    def record_compute(
        self,
        units: float,
        *,
        device: str = "cpu",
        job_id: str | None = None,
        parent_job_id: str | None = None,
    ) -> None:
        if device not in SUPPORTED_COMPUTE_DEVICES:
            raise ValueError(f"device must be one of {SUPPORTED_COMPUTE_DEVICES}, got {device!r}")
        if isinstance(units, bool) or not isinstance(units, (int, float)) or not math.isfinite(units) or units < 0:
            raise ValueError(f"compute units must be a finite nonnegative number, got {units!r}")
        if parent_job_id is not None and job_id is None:
            raise ValueError("a nested job needs its own job_id")
        if job_id is not None and job_id in self.job_records:
            raise ValueError(f"job {job_id!r} already recorded; a repeated job must not be counted twice")
        if parent_job_id is not None:
            parent = self.job_records.get(parent_job_id)
            if parent is None or parent["nested"]:
                raise ValueError(f"parent {parent_job_id!r} must be a recorded top-level job")
            self.job_records[job_id] = {"device": device, "units": float(units), "nested": True, "parent": parent_job_id}
            return
        used = self._total_compute_used() or 0.0
        if used + units > self.compute_units:
            raise RuntimeError("compute cap exceeded")
        self.compute_used_by_device[device] = self.compute_used_by_device.get(device, 0.0) + units
        if job_id is not None:
            self.job_records[job_id] = {"device": device, "units": float(units), "nested": False, "parent": None}

    def validate_write_path(self, path: Path, *, experiment_id: str | None = None) -> Path:
        """Allow only agent_state or experiments/<id>; reject traversal and symlink escapes."""
        raw = Path(path)
        if raw.is_absolute():
            candidate = raw
        else:
            candidate = self.repository_root / raw
        resolved = candidate.resolve(strict=False)
        try:
            relative = resolved.relative_to(self.repository_root)
        except ValueError as exc:
            raise ValueError("write path escapes repository root") from exc
        parts = relative.parts
        allowed = bool(parts and parts[0] == "agent_state")
        if parts and parts[0] == "experiments":
            allowed = len(parts) >= 2 and (experiment_id is None or parts[1] == experiment_id)
        if not allowed:
            raise ValueError("write path must be under agent_state/ or experiments/<id>/")
        return resolved

    def snapshot(self, *, now: float | None = None) -> dict[str, object]:
        elapsed = (time.monotonic() if now is None else now) - self.started_at
        total = self._total_compute_used()
        return {
            "wall_clock_seconds": elapsed,
            "wall_clock_cap_seconds": self.wall_clock_seconds,
            "wall_clock_exceeded": elapsed > self.wall_clock_seconds,
            "compute_used": total,
            "compute_used_by_device": {
                device: self.compute_used_by_device.get(device) for device in SUPPORTED_COMPUTE_DEVICES
            },
            "compute_cap": self.compute_units,
            "compute_exceeded": None if total is None else total > self.compute_units,
            "nested_jobs_excluded": sum(1 for record in self.job_records.values() if record["nested"]),
            "estimated_cost_usd": None,
            "estimated_cost_status": "not tracked: the project spends no money",
            "experiments_started": self.experiments_started,
            "experiment_attempts_refused": self.experiment_attempts_refused,
            "max_experiments": self.max_experiments,
            "experiments_exceeded": self.experiment_attempts_refused > 0,
        }
