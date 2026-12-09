"""R115 Flash/archive size diff and candidate artifact comparison.

Compares actual packaged artifacts per candidate, accounting for code, model AppVars,
tokenizer, metadata, alignment, and target archive allocation. Shows RAM separately via R45
and distinguishes serialized file sizes from allocated archive/flash footprint.
Label: [host] (or [CEmu-standin-rom] for stand-in sector allocation).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.archive_sector_model import (
    SECTOR_BYTES,
    USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
    align_size,
    simulate_sector_packing,
)
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES
from tools.ffn_observatory.research.size_budget import RamAllocation

ALLOWED_CATEGORIES = ("code", "model_appvars", "tokenizer", "metadata", "other")
ALLOWED_STORAGE = ("archive", "ram", "external", "excluded")
RESULT_LABEL = "[host]"
SCHEMA_VERSION = "ffn_flash_size_diff_v1"


@dataclass(frozen=True)
class Artifact:
    name: str
    size_bytes: int | None = None
    path: str | None = None
    category: str = "other"
    storage: str = "archive"
    alignment_bytes: int = 1
    layer: int | None = None
    appvar: bool = False
    excluded: bool = False
    exclusion_reason: str | None = None


def _validate_non_negative_int(value: Any, name: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise ValueError(f"{name} must be a non-negative integer or null: {value!r}")


def _validate_positive_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer >= 1: {value!r}")


def parse_artifact(item: Artifact | dict) -> Artifact:
    if isinstance(item, Artifact):
        art = item
    elif isinstance(item, dict):
        art = Artifact(**item)
    else:
        raise TypeError(f"expected Artifact or dict, got {type(item).__name__}")

    if not isinstance(art.name, str) or not art.name.strip():
        raise ValueError("artifact name must be a non-empty string")

    category = art.category
    if category not in ALLOWED_CATEGORIES:
        raise ValueError(f"unsupported category {category!r} for artifact {art.name!r}; allowed: {ALLOWED_CATEGORIES}")

    storage = art.storage
    if storage not in ALLOWED_STORAGE:
        raise ValueError(f"unsupported storage {storage!r} for artifact {art.name!r}; allowed: {ALLOWED_STORAGE}")

    _validate_positive_int(art.alignment_bytes, f"alignment_bytes for {art.name}")

    if art.layer is not None and (isinstance(art.layer, bool) or not isinstance(art.layer, int) or art.layer < 0):
        raise ValueError(f"layer index for {art.name} must be a non-negative integer")

    resolved_size: int
    if art.path is not None:
        p = Path(art.path)
        if not p.is_file():
            raise FileNotFoundError(f"artifact path not found on host: {art.path}")
        stat_size = p.stat().st_size
        if art.size_bytes is not None:
            if art.size_bytes != stat_size:
                raise ValueError(
                    f"artifact {art.name} size mismatch: declared {art.size_bytes} != stat {stat_size} ({art.path})"
                )
            resolved_size = art.size_bytes
        else:
            resolved_size = stat_size
    elif art.size_bytes is not None:
        _validate_non_negative_int(art.size_bytes, f"size_bytes for {art.name}")
        resolved_size = art.size_bytes
    else:
        raise ValueError(f"artifact {art.name} must provide either size_bytes or an existing path")

    is_excluded = art.excluded or (storage == "excluded")
    exclusion_reason = art.exclusion_reason
    if is_excluded and not exclusion_reason:
        exclusion_reason = "unspecified exclusion"

    return Artifact(
        name=art.name.strip(),
        size_bytes=resolved_size,
        path=art.path,
        category=category,
        storage="excluded" if is_excluded else storage,
        alignment_bytes=art.alignment_bytes,
        layer=art.layer,
        appvar=art.appvar,
        excluded=is_excluded,
        exclusion_reason=exclusion_reason if is_excluded else None,
    )


def parse_ram_allocation(item: RamAllocation | dict) -> RamAllocation:
    if isinstance(item, RamAllocation):
        alloc = item
    elif isinstance(item, dict):
        alloc = RamAllocation(**item)
    else:
        raise TypeError(f"expected RamAllocation or dict, got {type(item).__name__}")

    if not isinstance(alloc.name, str) or not alloc.name.strip():
        raise ValueError("RAM allocation name must be a non-empty string")
    for field_name, value in (("size_bytes", alloc.size_bytes), ("start", alloc.start), ("end", alloc.end)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"RAM allocation {alloc.name} {field_name} must be an integer")
    if alloc.size_bytes < 0:
        raise ValueError(f"RAM allocation {alloc.name} size_bytes cannot be negative")
    if alloc.start < 0 or alloc.end <= alloc.start:
        raise ValueError(f"invalid RAM lifetime interval [{alloc.start}, {alloc.end}) for {alloc.name}")
    return alloc


def compute_peak_ram(allocations: Sequence[RamAllocation]) -> int:
    if not allocations:
        return 0
    points = sorted({p for item in allocations for p in (item.start, item.end)})
    return max(sum(item.size_bytes for item in allocations if item.start <= point < item.end) for point in points)


def account_candidate_package(
    candidate: dict | Any,
    *,
    default_profile: dict | None = None,
) -> dict:
    """Account all packaged artifacts, alignment, RAM, and sector allocation for one candidate [host]."""
    if isinstance(candidate, dict):
        name = candidate.get("name", "candidate")
        raw_artifacts = candidate.get("artifacts", [])
        raw_ram = candidate.get("ram_allocations", [])
        profile = candidate.get("profile", default_profile or {"version": "default_v1"})
        packaging_overhead_bytes = candidate.get("packaging_overhead_bytes")
        runtime_overhead_bytes = candidate.get("runtime_overhead_bytes")
        send_order = candidate.get("send_order")
    else:
        name = getattr(candidate, "name", "candidate")
        raw_artifacts = getattr(candidate, "artifacts", [])
        raw_ram = getattr(candidate, "ram_allocations", [])
        profile = getattr(candidate, "profile", default_profile or {"version": "default_v1"})
        packaging_overhead_bytes = getattr(candidate, "packaging_overhead_bytes", None)
        runtime_overhead_bytes = getattr(candidate, "runtime_overhead_bytes", None)
        send_order = getattr(candidate, "send_order", None)

    if not isinstance(profile, dict) or not profile.get("version"):
        raise ValueError("profile must be a dict with a non-empty 'version'")

    _validate_non_negative_int(packaging_overhead_bytes, "packaging_overhead_bytes")
    _validate_non_negative_int(runtime_overhead_bytes, "runtime_overhead_bytes")

    archive_capacity_bytes = profile.get("archive_capacity_bytes")
    ram_capacity_bytes = profile.get("ram_capacity_bytes")
    usable_sectors = profile.get("usable_sectors", USABLE_SECTORS_IN_CEMU_STANDIN_ROM)
    appvar_limit = profile.get("appvar_payload_limit_bytes", MAXIMUM_APPVAR_PAYLOAD_BYTES)

    _validate_non_negative_int(archive_capacity_bytes, "archive_capacity_bytes")
    _validate_non_negative_int(ram_capacity_bytes, "ram_capacity_bytes")
    _validate_positive_int(usable_sectors, "usable_sectors")
    _validate_positive_int(appvar_limit, "appvar_payload_limit_bytes")

    parsed_artifacts = [parse_artifact(a) for a in raw_artifacts]
    names = [a.name for a in parsed_artifacts]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique within candidate package")

    parsed_ram = [parse_ram_allocation(r) for r in raw_ram]
    ram_names = [r.name for r in parsed_ram]
    if len(ram_names) != len(set(ram_names)):
        raise ValueError("RAM allocation names must be unique within candidate package")

    included_artifacts: list[Artifact] = []
    excluded_artifacts: list[Artifact] = []
    for art in parsed_artifacts:
        if art.excluded:
            excluded_artifacts.append(art)
        else:
            included_artifacts.append(art)

    categories_serialized: dict[str, int] = {cat: 0 for cat in ALLOWED_CATEGORIES}
    categories_aligned: dict[str, int] = {cat: 0 for cat in ALLOWED_CATEGORIES}
    per_layer_storage: dict[str, int] = {}
    artifact_rows = []
    appvar_items: list[tuple[str, int]] = []

    for art in included_artifacts:
        raw_size = art.size_bytes if art.size_bytes is not None else 0
        aligned_size = align_size(raw_size, art.alignment_bytes)

        if art.storage in ("archive", "external"):
            categories_serialized[art.category] += raw_size
            categories_aligned[art.category] += aligned_size
            if art.layer is not None:
                per_layer_storage[str(art.layer)] = per_layer_storage.get(str(art.layer), 0) + raw_size

        if art.appvar:
            if art.storage != "archive":
                raise ValueError(f"AppVar {art.name} must have storage='archive', got {art.storage!r}")
            if raw_size > MAXIMUM_APPVAR_PAYLOAD_BYTES:
                raise ValueError(
                    f"AppVar payload {art.name} is {raw_size} bytes; exceeds maximum {MAXIMUM_APPVAR_PAYLOAD_BYTES}"
                )
            appvar_items.append((art.name, raw_size))

        artifact_rows.append({
            "name": art.name,
            "path": art.path,
            "category": art.category,
            "storage": art.storage,
            "layer": art.layer,
            "serialized_bytes": raw_size,
            "aligned_bytes": aligned_size,
            "alignment_bytes": art.alignment_bytes,
            "alignment_slack_bytes": aligned_size - raw_size,
            "appvar": art.appvar,
        })

    excluded_rows = [
        {
            "name": art.name,
            "path": art.path,
            "category": art.category,
            "size_bytes": art.size_bytes,
            "reason": art.exclusion_reason,
        }
        for art in excluded_artifacts
    ]
    excluded_bytes_total = sum(art.size_bytes or 0 for art in excluded_artifacts)

    total_serialized_bytes = sum(categories_serialized.values())
    total_aligned_serialized_bytes = sum(categories_aligned.values())
    alignment_slack_bytes = total_aligned_serialized_bytes - total_serialized_bytes

    appvar_dict = dict(appvar_items)
    if send_order is not None:
        ordered_appvar_sizes = []
        for av_name in send_order:
            if av_name in appvar_dict:
                ordered_appvar_sizes.append(appvar_dict[av_name])
            else:
                raise ValueError(f"send_order names unknown AppVar {av_name!r}")
        if len(ordered_appvar_sizes) != len(appvar_items):
            raise ValueError("send_order must list every candidate AppVar exactly once")
    else:
        ordered_appvar_sizes = [size for _, size in appvar_items]

    appvar_payloads_fit = all(size <= appvar_limit for size in ordered_appvar_sizes)

    if ordered_appvar_sizes:
        sector_sim = simulate_sector_packing(
            ordered_appvar_sizes,
            overhead_bytes=0,
            usable_sectors=usable_sectors,
        )
        archive_allocated_sectors = sector_sim["sectors_used"]
        allocated_archive_flash_bytes = sector_sim["total_allocated_flash_bytes"]
        sector_slack_bytes = sector_sim["sector_slack_bytes"]
        sectors_fit = sector_sim["fits_standin_rom"]
    else:
        archive_allocated_sectors = 0
        allocated_archive_flash_bytes = 0
        sector_slack_bytes = 0
        sectors_fit = True

    total_archive_with_packaging = (
        None if packaging_overhead_bytes is None else total_aligned_serialized_bytes + packaging_overhead_bytes
    )

    if not appvar_payloads_fit or not sectors_fit:
        archive_status = "does_not_fit"
    elif packaging_overhead_bytes is None:
        archive_status = "unknown"
    elif archive_capacity_bytes is not None:
        archive_status = "fits" if total_archive_with_packaging <= archive_capacity_bytes else "does_not_fit"
    else:
        archive_status = "fits"

    peak_ram_bytes = compute_peak_ram(parsed_ram)
    total_ram_with_runtime = None if runtime_overhead_bytes is None else peak_ram_bytes + runtime_overhead_bytes

    if runtime_overhead_bytes is None:
        ram_status = "unknown"
    elif ram_capacity_bytes is not None:
        ram_status = "fits" if total_ram_with_runtime <= ram_capacity_bytes else "does_not_fit"
    else:
        ram_status = "fits"

    if "does_not_fit" in (archive_status, ram_status):
        fit_status = "does_not_fit"
    elif archive_status == "fits" and ram_status == "fits":
        fit_status = "fits"
    else:
        fit_status = "unknown"

    return {
        "candidate_name": name,
        "feature": "R115",
        "result_label": RESULT_LABEL,
        "target_profile": profile,
        "artifacts": artifact_rows,
        "excluded_artifacts": excluded_rows,
        "excluded_bytes_total": excluded_bytes_total,
        "categories_serialized_bytes": categories_serialized,
        "categories_aligned_bytes": categories_aligned,
        "total_serialized_bytes": total_serialized_bytes,
        "total_aligned_serialized_bytes": total_aligned_serialized_bytes,
        "alignment_slack_bytes": alignment_slack_bytes,
        "per_layer_storage_bytes": per_layer_storage,
        "appvar_count": len(appvar_items),
        "appvar_payload_limit_bytes": appvar_limit,
        "appvar_payloads_fit": appvar_payloads_fit,
        "archive_allocated_sectors": archive_allocated_sectors,
        "sector_size_bytes": SECTOR_BYTES,
        "usable_sectors": usable_sectors,
        "sectors_fit": sectors_fit,
        "allocated_archive_flash_bytes": allocated_archive_flash_bytes,
        "sector_slack_bytes": sector_slack_bytes,
        "packaging_overhead_bytes": packaging_overhead_bytes,
        "total_archive_with_packaging_bytes": total_archive_with_packaging,
        "archive_capacity_bytes": archive_capacity_bytes,
        "archive_capacity_status": archive_status,
        "ram_allocations": [asdict(r) for r in parsed_ram],
        "peak_simultaneous_ram_bytes": peak_ram_bytes,
        "runtime_overhead_bytes": runtime_overhead_bytes,
        "total_ram_with_runtime_bytes": total_ram_with_runtime,
        "ram_capacity_bytes": ram_capacity_bytes,
        "ram_capacity_status": ram_status,
        "fit_status": fit_status,
    }


def diff_candidate_packages(
    baseline: dict | Any,
    candidate: dict | Any,
    *,
    default_profile: dict | None = None,
) -> dict:
    """Compute exact candidate size diff against baseline [host]."""
    base_acc = account_candidate_package(baseline, default_profile=default_profile)
    cand_acc = account_candidate_package(candidate, default_profile=default_profile)

    delta_categories_serialized = {
        cat: cand_acc["categories_serialized_bytes"][cat] - base_acc["categories_serialized_bytes"][cat]
        for cat in ALLOWED_CATEGORIES
    }
    delta_categories_aligned = {
        cat: cand_acc["categories_aligned_bytes"][cat] - base_acc["categories_aligned_bytes"][cat]
        for cat in ALLOWED_CATEGORIES
    }

    delta_total_serialized = cand_acc["total_serialized_bytes"] - base_acc["total_serialized_bytes"]
    delta_total_aligned = cand_acc["total_aligned_serialized_bytes"] - base_acc["total_aligned_serialized_bytes"]
    delta_alignment_slack = cand_acc["alignment_slack_bytes"] - base_acc["alignment_slack_bytes"]

    delta_sectors = cand_acc["archive_allocated_sectors"] - base_acc["archive_allocated_sectors"]
    delta_allocated_flash = cand_acc["allocated_archive_flash_bytes"] - base_acc["allocated_archive_flash_bytes"]
    delta_sector_slack = cand_acc["sector_slack_bytes"] - base_acc["sector_slack_bytes"]

    cand_pkg_ovh = cand_acc["packaging_overhead_bytes"]
    base_pkg_ovh = base_acc["packaging_overhead_bytes"]
    delta_packaging_overhead = None if (cand_pkg_ovh is None or base_pkg_ovh is None) else cand_pkg_ovh - base_pkg_ovh

    delta_peak_ram = cand_acc["peak_simultaneous_ram_bytes"] - base_acc["peak_simultaneous_ram_bytes"]
    cand_rt_ovh = cand_acc["runtime_overhead_bytes"]
    base_rt_ovh = base_acc["runtime_overhead_bytes"]
    delta_runtime_overhead = None if (cand_rt_ovh is None or base_rt_ovh is None) else cand_rt_ovh - base_rt_ovh

    delta_excluded_bytes = cand_acc["excluded_bytes_total"] - base_acc["excluded_bytes_total"]
    delta_excluded_count = len(cand_acc["excluded_artifacts"]) - len(base_acc["excluded_artifacts"])

    base_art_map = {a["name"]: a for a in base_acc["artifacts"]}
    cand_art_map = {a["name"]: a for a in cand_acc["artifacts"]}

    all_names = sorted(set(base_art_map) | set(cand_art_map))
    added_artifacts = []
    removed_artifacts = []
    modified_artifacts = []
    unchanged_artifacts = []

    for name in all_names:
        if name in cand_art_map and name not in base_art_map:
            added_artifacts.append(cand_art_map[name])
        elif name in base_art_map and name not in cand_art_map:
            removed_artifacts.append(base_art_map[name])
        else:
            b_item = base_art_map[name]
            c_item = cand_art_map[name]
            delta_bytes = c_item["serialized_bytes"] - b_item["serialized_bytes"]
            delta_aligned = c_item["aligned_bytes"] - b_item["aligned_bytes"]
            cat_changed = b_item["category"] != c_item["category"]
            storage_changed = b_item["storage"] != c_item["storage"]

            if delta_bytes != 0 or delta_aligned != 0 or cat_changed or storage_changed:
                modified_artifacts.append({
                    "name": name,
                    "baseline_serialized_bytes": b_item["serialized_bytes"],
                    "candidate_serialized_bytes": c_item["serialized_bytes"],
                    "delta_serialized_bytes": delta_bytes,
                    "baseline_aligned_bytes": b_item["aligned_bytes"],
                    "candidate_aligned_bytes": c_item["aligned_bytes"],
                    "delta_aligned_bytes": delta_aligned,
                    "baseline_category": b_item["category"],
                    "candidate_category": c_item["category"],
                    "category_changed": cat_changed,
                    "baseline_storage": b_item["storage"],
                    "candidate_storage": c_item["storage"],
                })
            else:
                unchanged_artifacts.append(name)

    base_fit = base_acc["fit_status"]
    cand_fit = cand_acc["fit_status"]
    if cand_fit == "does_not_fit" and base_fit != "does_not_fit":
        verdict = "regressed"
        verdict_notes = "Candidate exceeds capacity budget (does_not_fit)"
    elif cand_fit == "fits" and base_fit != "fits":
        verdict = "improved"
        verdict_notes = "Candidate meets all capacity constraints and known overheads"
    elif cand_fit == "unknown":
        verdict = "unknown"
        verdict_notes = (
            "Candidate has unknown packaging or runtime overhead; unconditional fit cannot be claimed"
        )
    elif delta_allocated_flash < 0 or (delta_allocated_flash == 0 and delta_total_serialized < 0):
        verdict = "improved"
        verdict_notes = f"Candidate reduced archive footprint by {-delta_allocated_flash} flash bytes ({-delta_sectors} sectors)"
    elif delta_allocated_flash > 0 or delta_total_serialized > 0:
        verdict = "regressed" if delta_sectors > 0 else "neutral_growth"
        verdict_notes = f"Candidate grew by {delta_allocated_flash} flash bytes ({delta_sectors} sectors)"
    else:
        verdict = "neutral"
        verdict_notes = "Candidate and baseline have identical archive and RAM footprints"

    return {
        "schema_version": SCHEMA_VERSION,
        "feature": "R115",
        "result_label": RESULT_LABEL,
        "baseline_name": base_acc["candidate_name"],
        "candidate_name": cand_acc["candidate_name"],
        "verdict": verdict,
        "verdict_notes": verdict_notes,
        "unconditional_fit_claimed": cand_fit == "fits" and cand_acc["packaging_overhead_bytes"] is not None,
        "diff": {
            "delta_categories_serialized_bytes": delta_categories_serialized,
            "delta_categories_aligned_bytes": delta_categories_aligned,
            "delta_total_serialized_bytes": delta_total_serialized,
            "delta_total_aligned_serialized_bytes": delta_total_aligned,
            "delta_alignment_slack_bytes": delta_alignment_slack,
            "delta_archive_allocated_sectors": delta_sectors,
            "delta_allocated_archive_flash_bytes": delta_allocated_flash,
            "delta_sector_slack_bytes": delta_sector_slack,
            "delta_packaging_overhead_bytes": delta_packaging_overhead,
            "packaging_overhead_propagated_unknown": delta_packaging_overhead is None,
            "delta_peak_ram_bytes": delta_peak_ram,
            "delta_runtime_overhead_bytes": delta_runtime_overhead,
            "runtime_overhead_propagated_unknown": delta_runtime_overhead is None,
            "delta_excluded_bytes": delta_excluded_bytes,
            "delta_excluded_count": delta_excluded_count,
        },
        "artifact_changes": {
            "added_count": len(added_artifacts),
            "removed_count": len(removed_artifacts),
            "modified_count": len(modified_artifacts),
            "unchanged_count": len(unchanged_artifacts),
            "added": added_artifacts,
            "removed": removed_artifacts,
            "modified": modified_artifacts,
            "unchanged": unchanged_artifacts,
        },
        "exclusions_disclosure": {
            "baseline_excluded": base_acc["excluded_artifacts"],
            "candidate_excluded": cand_acc["excluded_artifacts"],
            "retained_exclusions": [
                c["name"]
                for c in cand_acc["excluded_artifacts"]
                if any(b["name"] == c["name"] for b in base_acc["excluded_artifacts"])
            ],
            "new_exclusions": [
                c["name"]
                for c in cand_acc["excluded_artifacts"]
                if not any(b["name"] == c["name"] for b in base_acc["excluded_artifacts"])
            ],
        },
        "capacity_status": {
            "baseline_archive_status": base_acc["archive_capacity_status"],
            "candidate_archive_status": cand_acc["archive_capacity_status"],
            "baseline_ram_status": base_acc["ram_capacity_status"],
            "candidate_ram_status": cand_acc["ram_capacity_status"],
            "baseline_fit_status": base_acc["fit_status"],
            "candidate_fit_status": cand_acc["fit_status"],
        },
        "baseline_summary": base_acc,
        "candidate_summary": cand_acc,
    }


def render_text_diff(diff: dict) -> str:
    """Format candidate size diff report as human-readable text table [host]."""
    d = diff["diff"]
    b = diff["baseline_summary"]
    c = diff["candidate_summary"]

    lines = [
        f"=== FLASH / ARCHIVE SIZE DIFF (R115) {RESULT_LABEL} ===",
        f"Baseline:  {diff['baseline_name']} ({b['fit_status']})",
        f"Candidate: {diff['candidate_name']} ({c['fit_status']})",
        f"Verdict:   {diff['verdict']} - {diff['verdict_notes']}",
        f"Unconditional fit claimed: {diff['unconditional_fit_claimed']}",
        "",
        "--- SERIALIZED BYTES BY CATEGORY ---",
        f"{'Category':<16} {'Baseline':>12} {'Candidate':>12} {'Delta':>12} {'Delta Aligned':>15}",
    ]
    for cat in ALLOWED_CATEGORIES:
        b_val = b["categories_serialized_bytes"][cat]
        c_val = c["categories_serialized_bytes"][cat]
        delta_val = d["delta_categories_serialized_bytes"][cat]
        delta_aligned = d["delta_categories_aligned_bytes"][cat]
        sign = "+" if delta_val > 0 else ""
        align_sign = "+" if delta_aligned > 0 else ""
        lines.append(f"{cat:<16} {b_val:>12} {c_val:>12} {sign}{delta_val:>11} {align_sign}{delta_aligned:>14}")

    tot_b = b["total_serialized_bytes"]
    tot_c = c["total_serialized_bytes"]
    d_tot = d["delta_total_serialized_bytes"]
    d_tot_align = d["delta_total_aligned_serialized_bytes"]
    tot_sign = "+" if d_tot > 0 else ""
    tot_align_sign = "+" if d_tot_align > 0 else ""
    lines.append(f"{'TOTAL SERIALIZED':<16} {tot_b:>12} {tot_c:>12} {tot_sign}{d_tot:>11} {tot_align_sign}{d_tot_align:>14}")

    lines.extend([
        "",
        "--- ARCHIVE & FLASH FOOTPRINT ---",
        f"Allocated sectors: baseline={b['archive_allocated_sectors']}, candidate={c['archive_allocated_sectors']}, delta={d['delta_archive_allocated_sectors']:+d} (limit={b['usable_sectors']})",
        f"Allocated flash:   baseline={b['allocated_archive_flash_bytes']} B, candidate={c['allocated_archive_flash_bytes']} B, delta={d['delta_allocated_archive_flash_bytes']:+d} B",
        f"Sector slack:      baseline={b['sector_slack_bytes']} B, candidate={c['sector_slack_bytes']} B, delta={d['delta_sector_slack_bytes']:+d} B",
        f"Packaging overhead: baseline={b['packaging_overhead_bytes']}, candidate={c['packaging_overhead_bytes']}, delta={d['delta_packaging_overhead_bytes']}",
        f"Archive status:    baseline={b['archive_capacity_status']}, candidate={c['archive_capacity_status']}",
        "",
        "--- RAM FOOTPRINT (SEPARATED) ---",
        f"Peak RAM:          baseline={b['peak_simultaneous_ram_bytes']} B, candidate={c['peak_simultaneous_ram_bytes']} B, delta={d['delta_peak_ram_bytes']:+d} B",
        f"Runtime overhead:  baseline={b['runtime_overhead_bytes']}, candidate={c['runtime_overhead_bytes']}, delta={d['delta_runtime_overhead_bytes']}",
        f"RAM status:        baseline={b['ram_capacity_status']}, candidate={c['ram_capacity_status']}",
        "",
        "--- EXCLUSIONS DISCLOSURE ---",
        f"Baseline excluded files:  {len(b['excluded_artifacts'])} ({b['excluded_bytes_total']} B)",
        f"Candidate excluded files: {len(c['excluded_artifacts'])} ({c['excluded_bytes_total']} B)",
    ])
    for ex in c["excluded_artifacts"]:
        lines.append(f"  * [candidate excluded] {ex['name']} ({ex['size_bytes']} B) - reason: {ex['reason']}")

    art_changes = diff["artifact_changes"]
    lines.extend([
        "",
        f"--- ARTIFACT LEVEL CHANGES (Added: {art_changes['added_count']}, Removed: {art_changes['removed_count']}, Modified: {art_changes['modified_count']}, Unchanged: {art_changes['unchanged_count']}) ---",
    ])
    for m in art_changes["modified"]:
        sign_m = "+" if m["delta_serialized_bytes"] > 0 else ""
        lines.append(
            f"  * {m['name']}: {m['baseline_serialized_bytes']} B -> {m['candidate_serialized_bytes']} B ({sign_m}{m['delta_serialized_bytes']} B)"
        )
    for a in art_changes["added"]:
        lines.append(f"  + Added: {a['name']} ({a['serialized_bytes']} B, category={a['category']})")
    for r in art_changes["removed"]:
        lines.append(f"  - Removed: {r['name']} ({r['serialized_bytes']} B, category={r['category']})")

    return "\n".join(lines)


def _load_input_file(path: str) -> dict:
    content = Path(path).read_text(encoding="utf-8")
    data = json.loads(content)
    if not isinstance(data, dict):
        raise TypeError(f"input file {path} must contain a JSON object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R115 Flash/archive candidate size diff [host].")
    parser.add_argument("--baseline", help="Path to baseline candidate package JSON")
    parser.add_argument("--candidate", required=True, help="Path to proposed candidate package JSON")
    parser.add_argument("--input", help="Optional path to unified comparison JSON containing {'baseline': ..., 'candidate': ...}")
    parser.add_argument("--output", help="Optional output JSON or text report path")
    parser.add_argument("--format", choices=["json", "text"], default="json", help="Output format (default: json)")

    args = parser.parse_args(argv)

    try:
        if args.baseline:
            base_data = _load_input_file(args.baseline)
            cand_data = _load_input_file(args.candidate)
            report = diff_candidate_packages(base_data, cand_data)
        elif args.input:
            unified = _load_input_file(args.input)
            if "baseline" in unified and "candidate" in unified:
                report = diff_candidate_packages(unified["baseline"], unified["candidate"])
            else:
                report = account_candidate_package(unified)
        else:
            cand_data = _load_input_file(args.candidate)
            report = account_candidate_package(cand_data)

        if args.format == "text":
            rendered = render_text_diff(report) if "diff" in report else json.dumps(report, indent=2)
        else:
            rendered = json.dumps(report, indent=2, allow_nan=False)

        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    except (FileNotFoundError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
