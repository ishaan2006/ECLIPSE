"""F52 split access guard: the only read path for split rows used by research tools.

Policy (default deny). Each split lists the principals allowed to read it:
- training: training and data diagnostics, plus the O1 baseline measurement.
- selection: selection search, the O1 baseline measurement, and monitors.
- probe (F51): monitors and the E047 audit only. Selection search is refused, so selection cannot tune on the probe.
- final_eval: no principal. It is never readable through this guard; the O47 broker is the only final-read path.

Every call is checked against the policy and the registry (the split must be frozen). Every attempt, allowed or denied,
is appended to a log with principal, purpose, split, decision and reason. The log never contains row text.
This governs tool-managed access. It does not stop someone who reads the files directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

FINAL_EVAL = "final_eval"


class SplitAccessDenied(PermissionError):
    """A read or count was refused by the policy, the registry state, or the final-eval rule."""


@dataclass(frozen=True)
class SplitPolicy:
    allowed: tuple[tuple[str, frozenset[str]], ...]

    @classmethod
    def default(cls) -> SplitPolicy:
        return cls(allowed=(
            ("training", frozenset({"training", "data_diagnostics", "baseline_measurement"})),
            ("selection", frozenset({"selection_search", "baseline_measurement", "monitor"})),
            ("probe", frozenset({"monitor", "e047_audit"})),
            (FINAL_EVAL, frozenset()),
        ))

    def principals_for(self, split: str) -> frozenset[str]:
        return dict(self.allowed).get(split, frozenset())

    def revoke(self, split: str, principal: str) -> SplitPolicy:
        """A new policy without the principal. The original is unchanged."""
        return SplitPolicy(allowed=tuple(
            (name, principals - {principal} if name == split else principals) for name, principals in self.allowed
        ))


def _log(log_path: Path, *, principal: str, purpose: str, split: str, decision: str, reason: str,
         candidate_id: str | None, split_hash: str | None, output_scope: str) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous = "0" * 64
    if log_path.exists() and log_path.stat().st_size:
        entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
        for entry in entries:
            digest = entry.pop("event_sha256", None)
            if entry.get("previous_event_sha256") != previous or digest != hashlib.sha256(
                json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest():
                raise ValueError("split access log integrity check failed")
            previous = digest
    event = {"at_utc": datetime.now(UTC).isoformat(timespec="seconds"), "principal": principal, "purpose": purpose,
             "split": split, "decision": decision, "reason": reason, "candidate_id": candidate_id,
             "split_hash": split_hash, "output_scope": output_scope, "previous_event_sha256": previous}
    event["event_sha256"] = hashlib.sha256(json.dumps(event, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def _authorize(split: str, principal: str, purpose: str, registry: dict, log_path: Path,
               policy: SplitPolicy, candidate_id: str | None, expected_split_hash: str | None,
               output_scope: str) -> Path:
    registered = registry.get(split)
    actual_hash = registered.get("sha256") if registered else None
    if split not in registry:
        _log(log_path, principal=principal, purpose=purpose, split=split, decision="denied", reason="unknown split",
             candidate_id=candidate_id, split_hash=expected_split_hash, output_scope=output_scope)
        raise ValueError(f"unknown split {split!r}")
    if split == FINAL_EVAL:
        reason = "final_eval is not readable through the split guard; the O47 broker is the only final-read path"
    elif principal not in policy.principals_for(split):
        reason = f"principal {principal!r} is not allowed to read split {split!r}"
    elif registry[split]["status"] != "frozen":
        reason = f"split {split!r} is not frozen"
    elif split == "probe" and (not candidate_id or not expected_split_hash):
        reason = "probe access requires an explicit candidate ID and split hash"
    elif split == "probe" and expected_split_hash != actual_hash:
        reason = "probe split hash does not match the frozen registry"
    else:
        _log(log_path, principal=principal, purpose=purpose, split=split, decision="allowed", reason="policy",
             candidate_id=candidate_id, split_hash=actual_hash, output_scope=output_scope)
        return Path(registry[split]["path"])
    _log(log_path, principal=principal, purpose=purpose, split=split, decision="denied", reason=reason,
         candidate_id=candidate_id, split_hash=expected_split_hash or actual_hash, output_scope=output_scope)
    raise SplitAccessDenied(reason)


def read_split_rows(split: str, *, principal: str, purpose: str, registry: dict, log_path: Path,
                    policy: SplitPolicy | None = None, candidate_id: str | None = None,
                    split_hash: str | None = None, output_scope: str = "rows") -> list[dict]:
    path = _authorize(split, principal, purpose, registry, Path(log_path), policy or SplitPolicy.default(),
                       candidate_id, split_hash, output_scope)
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def count_split_rows(split: str, *, principal: str, purpose: str, registry: dict, log_path: Path,
                     policy: SplitPolicy | None = None, candidate_id: str | None = None,
                     split_hash: str | None = None, output_scope: str = "count") -> int:
    path = _authorize(split, principal, purpose, registry, Path(log_path), policy or SplitPolicy.default(),
                       candidate_id, split_hash, output_scope)
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def guard_split_access(split: str, *, principal: str, purpose: str, registry: dict, log_path: Path,
                       policy: SplitPolicy | None = None, candidate_id: str | None = None,
                       split_hash: str | None = None, output_scope: str = "guard") -> Path:
    """Authorize access to a split without returning its content, or raise SplitAccessDenied."""
    return _authorize(split, principal, purpose, registry, Path(log_path), policy or SplitPolicy.default(),
                      candidate_id, split_hash, output_scope)


def check_run_split_access(manifest: dict, *, principal: str = "viewer", purpose: str = "run_access",
                           registry: dict | None = None, log_path: Path | None = None,
                           policy: SplitPolicy | None = None, candidate_id: str | None = None,
                           split_hash: str | None = None) -> None:
    """Enforce split-access policy on a run manifest if it touches protected splits (probe, final_eval)."""
    scope = manifest.get("scope")
    split = manifest.get("split")
    target_split = None
    if scope in ("probe", FINAL_EVAL) or split in ("probe", FINAL_EVAL) or manifest.get("protected") is True:
        target_split = split or scope or "probe"
    if target_split is None:
        return

    active_policy = policy or SplitPolicy.default()
    active_log = Path(log_path or manifest.get("access_log") or "build/ffn_observatory/split_access.log")
    active_cand = (
        candidate_id
        or manifest.get("candidate_id")
        or manifest.get("provenance", {}).get("candidate_id")
        or manifest.get("run_id")
    )
    active_hash = (
        split_hash
        or manifest.get("split_sha256")
        or manifest.get("fingerprints", {}).get("model")
        or manifest.get("provenance", {}).get("checkpoint_sha256")
        or manifest.get("provenance", {}).get("model_fingerprint")
    )
    actual_registry = registry or {
        target_split: {
            "path": Path(manifest.get("run_directory", ".")),
            "status": "frozen",
            "sha256": active_hash,
        }
    }
    _authorize(
        target_split,
        principal,
        purpose,
        actual_registry,
        active_log,
        active_policy,
        candidate_id=active_cand,
        expected_split_hash=active_hash,
        output_scope="run_access",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.ffn_observatory.research.split_access")
    subparsers = parser.add_subparsers(dest="command", required=True)

    read_parser = subparsers.add_parser("read", help="read rows from a split under the access guard")
    read_parser.add_argument("--split", required=True)
    read_parser.add_argument("--principal", required=True)
    read_parser.add_argument("--purpose", required=True)
    read_parser.add_argument("--registry", required=True, type=Path)
    read_parser.add_argument("--log", required=True, type=Path)
    read_parser.add_argument("--candidate-id", default=None)
    read_parser.add_argument("--split-hash", default=None)

    count_parser = subparsers.add_parser("count", help="count rows in a split under the access guard")
    count_parser.add_argument("--split", required=True)
    count_parser.add_argument("--principal", required=True)
    count_parser.add_argument("--purpose", required=True)
    count_parser.add_argument("--registry", required=True, type=Path)
    count_parser.add_argument("--log", required=True, type=Path)
    count_parser.add_argument("--candidate-id", default=None)
    count_parser.add_argument("--split-hash", default=None)

    args = parser.parse_args(argv)
    try:
        reg = json.loads(args.registry.read_text(encoding="utf-8"))
        if args.command == "read":
            rows = read_split_rows(
                args.split,
                principal=args.principal,
                purpose=args.purpose,
                registry=reg,
                log_path=args.log,
                candidate_id=args.candidate_id,
                split_hash=args.split_hash,
            )
            print(json.dumps(rows, indent=2))
        elif args.command == "count":
            c = count_split_rows(
                args.split,
                principal=args.principal,
                purpose=args.purpose,
                registry=reg,
                log_path=args.log,
                candidate_id=args.candidate_id,
                split_hash=args.split_hash,
            )
            print(f"count={c}")
        return 0
    except (SplitAccessDenied, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
