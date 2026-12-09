"""R45 host-side accounting for serialized artifacts and simultaneous RAM lifetimes."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tools.archive_sector_model import count_sectors_next_fit
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES


@dataclass(frozen=True)
class Artifact:
    name: str
    path: str
    storage: str
    layer: int | None = None
    appvar: bool = False


@dataclass(frozen=True)
class RamAllocation:
    name: str
    size_bytes: int
    start: int
    end: int


def account_size_budget(
    artifacts: Sequence[Artifact],
    allocations: Sequence[RamAllocation],
    *,
    profile: dict,
    packaging_overhead_bytes: int | None = None,
    runtime_overhead_bytes: int | None = None,
) -> dict:
    """Count on-disk bytes and live RAM intervals; ``None`` overhead means unknown."""
    if not isinstance(profile, dict) or not isinstance(profile.get("version"), str) or not profile["version"]:
        raise ValueError("profile must have a non-empty version")
    for label, overhead in (("packaging", packaging_overhead_bytes), ("runtime", runtime_overhead_bytes)):
        if overhead is not None and (isinstance(overhead, bool) or not isinstance(overhead, int) or overhead < 0):
            raise ValueError(f"{label}_overhead_bytes must be a non-negative integer or unknown")
    names = [item.name for item in artifacts]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")
    if len({item.name for item in allocations}) != len(allocations):
        raise ValueError("RAM allocation names must be unique")
    per_layer: dict[int, int] = {}
    storage: dict[str, int] = {}
    artifact_rows = []
    appvar_sizes = []
    for artifact in artifacts:
        path = Path(artifact.path)
        if artifact.storage not in {"archive", "ram", "external"}:
            raise ValueError(f"unsupported storage for {artifact.name}: {artifact.storage}")
        size = path.stat().st_size
        storage[artifact.storage] = storage.get(artifact.storage, 0) + size
        if artifact.layer is not None:
            if isinstance(artifact.layer, bool) or artifact.layer < 0:
                raise ValueError(f"invalid layer for {artifact.name}")
            per_layer[artifact.layer] = per_layer.get(artifact.layer, 0) + size
        if artifact.appvar:
            if size > MAXIMUM_APPVAR_PAYLOAD_BYTES:
                raise ValueError(f"AppVar payload {artifact.name} exceeds {MAXIMUM_APPVAR_PAYLOAD_BYTES} bytes")
            appvar_sizes.append(size)
        artifact_rows.append({"name": artifact.name, "path": str(path), "storage": artifact.storage,
                              "layer": artifact.layer, "serialized_bytes": size, "appvar": artifact.appvar})

    if not allocations:
        peak_ram = 0
    else:
        for item in allocations:
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (item.size_bytes, item.start, item.end)):
                raise ValueError(f"RAM allocation {item.name} values must be integers")
            if item.size_bytes < 0 or item.start < 0 or item.end <= item.start:
                raise ValueError(f"invalid RAM lifetime or size for {item.name}")
        points = sorted({p for item in allocations for p in (item.start, item.end)})
        peak_ram = max(sum(item.size_bytes for item in allocations if item.start <= point < item.end) for point in points)

    archive_capacity = profile.get("archive_capacity_bytes")
    ram_capacity = profile.get("ram_capacity_bytes")
    appvar_limit = profile.get("appvar_payload_limit_bytes", MAXIMUM_APPVAR_PAYLOAD_BYTES)
    if any(value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0)
           for value in (archive_capacity, ram_capacity, appvar_limit)):
        raise ValueError("profile capacities must be non-negative integers or null")
    archive_bytes = storage.get("archive", 0)
    archive_with_packaging = None if packaging_overhead_bytes is None else archive_bytes + packaging_overhead_bytes
    ram_with_runtime = None if runtime_overhead_bytes is None else peak_ram + runtime_overhead_bytes
    appvar_fits = all(size <= appvar_limit for size in appvar_sizes)
    archive_status = _fit(archive_with_packaging, archive_capacity)
    ram_status = _fit(ram_with_runtime, ram_capacity)
    status = "does_not_fit" if "does_not_fit" in (archive_status, ram_status) or not appvar_fits else (
        "fits" if archive_status == ram_status == "fits" else "unknown"
    )
    return {
        "feature": "R45", "result_label": "[host]", "target_profile": profile,
        "artifacts": artifact_rows, "storage_bytes": storage,
        "per_layer_storage_bytes": {str(layer): value for layer, value in sorted(per_layer.items())},
        "per_layer_sum_bytes": sum(per_layer.values()),
        "layer_attributed_storage_bytes": sum(per_layer.values()),
        "unattributed_storage_bytes": sum(row["serialized_bytes"] for row in artifact_rows if row["layer"] is None),
        "appvar_payload_limit_bytes": appvar_limit, "appvar_payloads_fit": appvar_fits,
        "archive_allocated_sectors": count_sectors_next_fit(appvar_sizes) if appvar_sizes else 0,
        "ram_allocations": [vars(item) for item in allocations], "peak_simultaneous_ram_bytes": peak_ram,
        "packaging_overhead_bytes": packaging_overhead_bytes, "runtime_overhead_bytes": runtime_overhead_bytes,
        "archive_capacity_status": archive_status, "ram_capacity_status": ram_status, "fit_status": status,
    }


def _fit(used: int | None, capacity: int | None) -> str:
    if capacity is None or used is None:
        return "unknown"
    return "fits" if used <= capacity else "does_not_fit"


def _read(path: str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {"profile", "artifacts", "ram_allocations", "packaging_overhead_bytes", "runtime_overhead_bytes"}:
        raise ValueError("input JSON must contain profile, artifacts, ram_allocations, and both overhead fields")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R45 serialized artifact and RAM lifetime budget [host].")
    parser.add_argument("--input", required=True, help="JSON budget description")
    args = parser.parse_args(argv)
    try:
        value = _read(args.input)
        result = account_size_budget(
            [Artifact(**item) for item in value["artifacts"]],
            [RamAllocation(**item) for item in value["ram_allocations"]],
            profile=value["profile"],
            packaging_overhead_bytes=value["packaging_overhead_bytes"],
            runtime_overhead_bytes=value["runtime_overhead_bytes"],
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
