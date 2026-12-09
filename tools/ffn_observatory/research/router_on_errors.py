"""R22: identity-safe joins between router observations and R03 positions. [host]

This is observational grouping only. Margin is the raw top-two router-logit
gap, entropy is entropy of that observation's router softmax, and neither is a
calibrated confidence or a causal explanation for an error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.ffn_observatory.research.positions import PositionRecord

JOIN_KEY_FIELDS = ("run_id", "sample_id", "position", "stage")
STAGE3_ROUTER_CAPABILITY = "stage3_sequence_router_logits"


@dataclass(frozen=True)
class RouterErrorRecord:
    run_id: str
    sample_id: str
    position: int
    stage: str
    layer: int
    chosen_expert: int
    margin: float | None
    entropy: float | None


def stage3_router_capability(*, available: bool, reason: str | None = None) -> dict[str, Any]:
    """Describe capability without inventing router observations for a model."""
    if available:
        if reason:
            raise ValueError("reason must be absent when router capability is available")
        return {"status": "available", "capability": STAGE3_ROUTER_CAPABILITY, "reason": None}
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("unsupported router capability requires a non-empty reason")
    return {"status": "unsupported", "capability": STAGE3_ROUTER_CAPABILITY, "reason": reason}


def _number(value: Any, name: str, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number" + (" or null" if optional else ""))
    return float(value)


def _identity(payload: Mapping[str, Any], *, source: str) -> tuple[str, str, int, str]:
    missing = [key for key in JOIN_KEY_FIELDS if key not in payload]
    if missing:
        raise ValueError(f"{source} missing join identity fields {missing}")
    run_id, sample_id, position, stage = (payload[key] for key in JOIN_KEY_FIELDS)
    if not isinstance(run_id, str) or not run_id or not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"{source} run_id and sample_id must be non-empty strings")
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError(f"{source} position must be a non-negative integer")
    if not isinstance(stage, str) or not stage:
        raise ValueError(f"{source} stage must be a non-empty string")
    return run_id, sample_id, position, stage


def _average(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def join_router_errors(
    *,
    positions: Sequence[Mapping[str, Any] | PositionRecord],
    routers: Sequence[Mapping[str, Any] | RouterErrorRecord],
    capability: Mapping[str, Any],
) -> dict[str, Any]:
    """Join by (run, sample, predicted target position, stage); report coverage and strata."""
    if capability.get("status") == "unsupported":
        if not isinstance(capability.get("reason"), str) or not capability["reason"].strip():
            raise ValueError("unsupported capability must include a reason")
        return {
            "status": "unsupported", "capability": capability.get("capability"),
            "reason": capability["reason"], "position_count": len(positions),
            "router_count": len(routers), "matched_count": 0, "unmatched_position_count": len(positions),
            "unmatched_router_count": len(routers), "excluded": {}, "strata": [],
            "interpretation": "unsupported capability; no router/error comparison was computed",
        }
    if capability.get("status") != "available":
        raise ValueError("capability status must be available or unsupported")

    router_by_identity: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for raw in routers:
        item = asdict(raw) if isinstance(raw, RouterErrorRecord) else dict(raw)
        identity = _identity(item, source="router row")
        if identity in router_by_identity:
            raise ValueError(f"duplicate router identity {identity}")
        layer, expert = item.get("layer"), item.get("chosen_expert")
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError(f"router row {identity}: layer must be a non-negative integer")
        if isinstance(expert, bool) or not isinstance(expert, int) or expert < 0:
            raise ValueError(f"router row {identity}: chosen_expert must be a non-negative integer")
        margin = _number(item.get("margin"), "margin", optional=True)
        entropy = _number(item.get("entropy"), "entropy", optional=True)
        if margin is not None and margin < 0:
            raise ValueError(f"router row {identity}: margin must be non-negative")
        if entropy is not None and entropy < 0:
            raise ValueError(f"router row {identity}: entropy must be non-negative")
        router_by_identity[identity] = {**item, "margin": margin, "entropy": entropy}

    position_by_identity: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for raw in positions:
        item = asdict(raw) if isinstance(raw, PositionRecord) else dict(raw)
        # R03's target_position is the causal target; use it, never input_position or row order.
        if "position" not in item:
            if "target_position" not in item:
                raise ValueError("position row requires target_position (or normalized position)")
            item["position"] = item["target_position"]
        if "stage" not in item:
            if "decode_mode" not in item:
                raise ValueError("position row requires stage (or normalized decode_mode)")
            item["stage"] = item["decode_mode"]
        identity = _identity(item, source="position row")
        if identity in position_by_identity:
            raise ValueError(f"duplicate position identity {identity}")
        position_by_identity[identity] = item

    strata: dict[tuple[Any, ...], dict[str, Any]] = {}
    excluded: dict[str, int] = defaultdict(int)
    matched = 0
    for identity, position in position_by_identity.items():
        router = router_by_identity.get(identity)
        if router is None:
            excluded["missing_router_observation"] += 1
            continue
        matched += 1
        origin = position.get("origin")
        if origin == "runtime":
            excluded["runtime_origin"] += 1
            continue
        if position.get("correct") is None:
            excluded["unscored_correctness"] += 1
            continue
        outcome = "right" if position["correct"] is True else "wrong"
        if position["correct"] not in (True, False):
            raise ValueError(f"position {identity}: correct must be boolean or null")
        category = position.get("category", position.get("position_class", "unknown"))
        digit_position = position.get("digit_position", position.get("digit_index"))
        if digit_position is None:
            indices = position.get("digit_indices", ())
            digit_position = next((index for index in indices if index is not None), None)
        key = (outcome, category, digit_position, router["layer"], identity[3])
        bucket = strata.setdefault(key, {"outcome": outcome, "category": category,
            "digit_position": digit_position, "layer": router["layer"], "stage": identity[3],
            "count": 0, "expert_counts": defaultdict(int), "margins": [], "entropies": []})
        bucket["count"] += 1
        bucket["expert_counts"][router["chosen_expert"]] += 1
        if router["margin"] is not None:
            bucket["margins"].append(router["margin"])
        if router["entropy"] is not None:
            bucket["entropies"].append(router["entropy"])

    rendered = []
    for key in sorted(strata, key=lambda value: tuple("" if part is None else str(part) for part in value)):
        bucket = strata[key]
        rendered.append({"outcome": bucket["outcome"], "category": bucket["category"],
            "digit_position": bucket["digit_position"], "layer": bucket["layer"], "stage": bucket["stage"],
            "count": bucket["count"], "expert_counts": dict(sorted(bucket["expert_counts"].items())),
            "mean_margin": _average(bucket["margins"]), "margin_count": len(bucket["margins"]),
            "mean_entropy": _average(bucket["entropies"]), "entropy_count": len(bucket["entropies"])})
    unmatched_routers = len(set(router_by_identity) - set(position_by_identity))
    return {"status": "ok", "capability": capability.get("capability"),
        "position_count": len(position_by_identity), "router_count": len(router_by_identity),
        "matched_count": matched, "unmatched_position_count": len(position_by_identity) - matched,
        "unmatched_router_count": unmatched_routers, "excluded": dict(sorted(excluded.items())),
        "strata": rendered,
        "interpretation": "descriptive associations only; router choice, margin, and entropy do not imply causation"}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
        if not isinstance(value, dict):
            raise TypeError(f"{path}:{line_number}: each row must be an object")
        rows.append(value)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R22: join router observations to R03 positions [host].")
    parser.add_argument("--positions", type=Path, required=True, help="R03 position JSONL")
    parser.add_argument("--routers", type=Path, required=True, help="router observation JSONL")
    parser.add_argument("--capability", choices=("available", "unsupported"), default="available")
    parser.add_argument("--unsupported-reason")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        capability = stage3_router_capability(available=args.capability == "available",
            reason=args.unsupported_reason)
        report = join_router_errors(positions=_load_rows(args.positions), routers=_load_rows(args.routers),
            capability=capability)
        rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return 0
    except (OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
