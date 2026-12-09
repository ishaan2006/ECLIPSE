"""Eval lockout ledger (O47 / R47): one protected execution per frozen candidate, enforced by an append-only log.

Identity. A candidate's key is the SHA-256 of its canonical metadata (checkpoint content hash, protocol hash, and the
suite description). A checkpoint content hash may be registered only once with one metadata set, so the same weights
cannot re-enter protected evaluation under a changed suite or split (CandidateFrozenError).

Leases. Reserving a candidate appends a lease_started event under an exclusive file lock. While a lease is started
(or recovered), concurrent reservations are refused ("in flight"). A completed lease returns cached results and refuses
new execution ("completed"). A failed lease is consumed ("consumed"). A crash leaves the lease started. Recovery is
allowed only for the same lease id and the recorded progress.

Only hashes, lease events, and result pointers are stored. No evaluation row text is read or written here.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

EVENTS_FILE_NAME = "events.jsonl"
LOCK_FILE_NAME = "ledger.lock"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class LeaseRefusedError(RuntimeError):
    """A reservation or recovery is not allowed in the current lease state."""


class CandidateFrozenError(RuntimeError):
    """A checkpoint content hash was registered before with different frozen metadata."""


@dataclass(frozen=True)
class ResumedLease:
    lease_id: str
    progress: dict


def _validate_metadata(metadata: dict) -> None:
    for field in ("checkpoint_sha256", "protocol_sha256"):
        value = metadata.get(field)
        if not isinstance(value, str) or not _HEX64.match(value):
            raise ValueError(f"{field} must be a 64-character lowercase hex hash")
    if not isinstance(metadata.get("suite"), dict) or not metadata["suite"]:
        raise ValueError("suite must be a nonempty object")


def candidate_key(metadata: dict) -> str:
    """Content identity of a candidate: canonical JSON of its frozen metadata, hashed."""
    _validate_metadata(metadata)
    canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class EvalLedger:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._events_path = self.directory / EVENTS_FILE_NAME
        self._lock_path = self.directory / LOCK_FILE_NAME

    # log access (always called under the lock)

    def _read_events(self) -> list[dict]:
        if not self._events_path.exists():
            return []
        events = [json.loads(line) for line in self._events_path.read_text(encoding="utf-8").splitlines() if line]
        previous = "0" * 64
        for event in events:
            recorded_hash = event.pop("event_sha256", None)
            if event.get("previous_event_sha256") != previous:
                raise ValueError("evaluation ledger event chain is broken")
            expected = hashlib.sha256(json.dumps(event, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if recorded_hash != expected:
                raise ValueError("evaluation ledger event hash mismatch")
            event["event_sha256"] = recorded_hash
            previous = recorded_hash
        return events

    def _append(self, event: dict) -> None:
        if self._events_path.exists() and self._events_path.stat().st_size:
            previous = self._read_events()[-1]["event_sha256"]
        else:
            previous = "0" * 64
        event["previous_event_sha256"] = previous
        event["event_sha256"] = hashlib.sha256(
            json.dumps(event, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        with self._events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _locked(self):
        ledger = self

        class _Lock:
            def __enter__(self_inner):
                self_inner.handle = ledger._lock_path.open("a+")
                fcntl.flock(self_inner.handle, fcntl.LOCK_EX)
                return ledger

            def __exit__(self_inner, *exc_info):
                fcntl.flock(self_inner.handle, fcntl.LOCK_UN)
                self_inner.handle.close()
                return False

        return _Lock()

    # derived state

    @staticmethod
    def _leases_for(events: list[dict], key: str) -> dict[str, dict]:
        leases: dict[str, dict] = {}
        for event in events:
            if event.get("key") != key:
                continue
            kind = event["event"]
            if kind == "lease_started":
                leases[event["lease_id"]] = {"state": "started", "progress": None, "owner": event.get("owner"),
                                              "owner_pid": event.get("owner_pid")}
            elif kind == "lease_completed" and event["lease_id"] in leases:
                leases[event["lease_id"]]["state"] = "completed"
                leases[event["lease_id"]]["result"] = {"result_sha256": event["result_sha256"],
                                                       "result_path": event["result_path"]}
            elif kind == "lease_failed" and event["lease_id"] in leases:
                leases[event["lease_id"]]["state"] = "failed"
            elif kind == "lease_progress" and event["lease_id"] in leases:
                leases[event["lease_id"]]["progress"] = event["progress"]
            elif kind == "lease_recovered" and event["lease_id"] in leases:
                leases[event["lease_id"]]["state"] = "started"
        return leases

    # public API

    def register_candidate(self, metadata: dict) -> str:
        key = candidate_key(metadata)
        with self._locked():
            events = self._read_events()
            checkpoint = metadata["checkpoint_sha256"]
            for event in events:
                if event["event"] == "candidate_registered" and event["checkpoint_sha256"] == checkpoint:
                    if event["key"] == key:
                        return key
                    raise CandidateFrozenError(
                        "this checkpoint content is already frozen with different protocol or suite metadata"
                    )
            self._append({"event": "candidate_registered", "key": key, "checkpoint_sha256": checkpoint,
                          "metadata": metadata, "at_utc": _now()})
        return key

    def _require_registered(self, events: list[dict], key: str) -> None:
        if not any(e["event"] == "candidate_registered" and e["key"] == key for e in events):
            raise ValueError(f"candidate {key[:12]} is not registered")

    def reserve(self, key: str, *, owner: str) -> str:
        with self._locked():
            events = self._read_events()
            self._require_registered(events, key)
            leases = self._leases_for(events, key)
            if any(lease["state"] == "completed" for lease in leases.values()):
                raise LeaseRefusedError("candidate already completed; use the cached result")
            if any(lease["state"] == "failed" for lease in leases.values()):
                raise LeaseRefusedError("candidate lease consumed by a failed execution")
            if any(lease["state"] == "started" for lease in leases.values()):
                raise LeaseRefusedError("candidate execution is in flight under another lease")
            lease_id = uuid.uuid4().hex
            self._append({"event": "lease_started", "key": key, "lease_id": lease_id, "owner": owner,
                          "owner_pid": os.getpid(),
                          "at_utc": _now()})
            return lease_id

    def _lease_of(self, events: list[dict], lease_id: str) -> tuple[str, dict]:
        for event in events:
            if event.get("event") == "lease_started" and event["lease_id"] == lease_id:
                key = event["key"]
                return key, self._leases_for(events, key)[lease_id]
        raise ValueError(f"unknown lease {lease_id}")

    def record_progress(self, lease_id: str, *, progress: dict) -> None:
        with self._locked():
            events = self._read_events()
            key, lease = self._lease_of(events, lease_id)
            if lease["state"] != "started":
                raise LeaseRefusedError(f"cannot record progress for a {lease['state']} lease")
            self._append({"event": "lease_progress", "key": key, "lease_id": lease_id, "progress": progress,
                          "at_utc": _now()})

    def recover(self, lease_id: str, *, progress_required: dict) -> ResumedLease:
        with self._locked():
            events = self._read_events()
            key, lease = self._lease_of(events, lease_id)
            if lease["state"] != "started":
                raise LeaseRefusedError(f"cannot recover a {lease['state']} lease")
            owner_pid = lease.get("owner_pid")
            if not isinstance(owner_pid, int) or owner_pid <= 0:
                raise LeaseRefusedError("lease has no valid owner PID; recovery refused")
            try:
                os.kill(owner_pid, 0)
            except ProcessLookupError:
                pass
            except PermissionError:
                raise LeaseRefusedError("cannot verify lease owner is dead; recovery refused") from None
            else:
                raise LeaseRefusedError("lease owner process is still alive; recovery refused")
            if lease["progress"] != progress_required:
                raise LeaseRefusedError("recorded progress does not match the frozen job; recovery refused")
            self._append({"event": "lease_recovered", "key": key, "lease_id": lease_id,
                          "progress": progress_required, "at_utc": _now()})
            return ResumedLease(lease_id=lease_id, progress=progress_required)

    def complete(self, lease_id: str, *, result_sha256: str, result_path: str) -> None:
        if not _HEX64.match(result_sha256):
            raise ValueError("result_sha256 must be a 64-character lowercase hex hash")
        with self._locked():
            events = self._read_events()
            key, lease = self._lease_of(events, lease_id)
            if lease["state"] != "started":
                raise LeaseRefusedError(f"cannot complete a {lease['state']} lease")
            self._append({"event": "lease_completed", "key": key, "lease_id": lease_id,
                          "result_sha256": result_sha256, "result_path": result_path, "at_utc": _now()})

    def fail(self, lease_id: str, *, reason: str) -> None:
        with self._locked():
            events = self._read_events()
            key, lease = self._lease_of(events, lease_id)
            if lease["state"] != "started":
                raise LeaseRefusedError(f"cannot fail a {lease['state']} lease")
            self._append({"event": "lease_failed", "key": key, "lease_id": lease_id, "reason": reason,
                          "at_utc": _now()})

    def cached_result(self, key: str) -> dict | None:
        with self._locked():
            leases = self._leases_for(self._read_events(), key)
        for lease in leases.values():
            if lease["state"] == "completed":
                return dict(lease["result"])
        return None
