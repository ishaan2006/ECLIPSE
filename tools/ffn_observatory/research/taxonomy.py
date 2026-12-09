"""Versioned bucket taxonomies with audited split access and aggregate-only views."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .split_access import SplitPolicy, read_split_rows

AXES = ("category", "operator", "digit_length", "phrasing_arm")


@dataclass(frozen=True)
class Taxonomy:
    """An immutable taxonomy revision; frozen revisions are content-addressed."""

    taxonomy_id: str
    revision: int
    status: str
    domains: tuple[tuple[str, tuple[str, ...]], ...]
    assignment_policy: str = "exact-one-value-per-axis-v1"
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.taxonomy_id or self.revision < 1 or self.status not in {"draft", "frozen"}:
            raise ValueError("taxonomy requires an ID, positive revision, and draft/frozen status")
        keys = tuple(key for key, _ in self.domains)
        if keys != AXES:
            raise ValueError(f"domains must define axes in this order: {AXES}")
        for key, values in self.domains:
            if not values or any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{key} domain must contain non-empty strings")
            if len(set(values)) != len(values):
                raise ValueError(f"{key} domain values must be unique")
        if self.status == "frozen" and not self.sha256:
            raise ValueError("frozen taxonomy requires a content hash")
        if self.status == "draft" and self.sha256 is not None:
            raise ValueError("draft taxonomy cannot have a frozen content hash")

    @classmethod
    def draft(cls, taxonomy_id: str, domains: Mapping[str, Sequence[str]]) -> Taxonomy:
        return cls(taxonomy_id, 1, "draft", _domains(domains))

    def revise(self, domains: Mapping[str, Sequence[str]]) -> Taxonomy:
        if self.status != "draft":
            raise ValueError("frozen taxonomy revisions are immutable")
        return Taxonomy(self.taxonomy_id, self.revision + 1, "draft", _domains(domains), self.assignment_policy)


def _domains(domains: Mapping[str, Sequence[str]]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if set(domains) != set(AXES):
        raise ValueError(f"domains must define exactly {AXES}")
    return tuple((axis, tuple(domains[axis])) for axis in AXES)


def _canonical_payload(taxonomy: Taxonomy) -> dict:
    return {"schema_version": 1, "taxonomy_id": taxonomy.taxonomy_id, "revision": taxonomy.revision,
            "assignment_policy": taxonomy.assignment_policy,
            "domains": {key: list(values) for key, values in taxonomy.domains}}


def freeze_taxonomy(taxonomy: Taxonomy) -> Taxonomy:
    if taxonomy.status != "draft":
        raise ValueError("only a draft taxonomy can be frozen")
    digest = hashlib.sha256(json.dumps(_canonical_payload(taxonomy), sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    return Taxonomy(taxonomy.taxonomy_id, taxonomy.revision, "frozen", taxonomy.domains,
                    taxonomy.assignment_policy, digest)


def _assignment(row: Mapping, taxonomy: Taxonomy) -> tuple[str, tuple[str, ...] | None]:
    domains = dict(taxonomy.domains)
    values: list[str] = []
    ambiguous = False
    for axis in AXES:
        value = row.get(axis)
        if isinstance(value, (list, tuple, set)):
            if len(value) != 1:
                ambiguous = True
                continue
            value = next(iter(value))
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            return "unassigned", None
        if value not in domains[axis]:
            return "unassigned", None
        values.append(value)
    if ambiguous:
        return "ambiguous", None
    if len(values) != len(AXES):
        return "unassigned", None
    return "assigned", tuple(values)


def preview_taxonomy(rows: Sequence[Mapping], taxonomy: Taxonomy) -> dict:
    """Return bucket counts plus ambiguous/unassigned row identities; never mutates source rows."""
    counts: Counter[tuple[str, ...]] = Counter()
    ambiguous: list[str] = []
    unassigned: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping")
        status, bucket = _assignment(row, taxonomy)
        row_id = str(row.get("row_id", index))
        if status == "assigned":
            counts[bucket] += 1
        elif status == "ambiguous":
            ambiguous.append(row_id)
        else:
            unassigned.append(row_id)
    return {"taxonomy_id": taxonomy.taxonomy_id, "revision": taxonomy.revision,
            "taxonomy_sha256": taxonomy.sha256, "assignment_policy": taxonomy.assignment_policy,
            "row_count": len(rows), "assigned_count": sum(counts.values()),
            "ambiguous_row_ids": ambiguous, "unassigned_row_ids": unassigned,
            "bucket_counts": [{"category": bucket[0], "operator": bucket[1], "digit_length": bucket[2],
                               "phrasing_arm": bucket[3], "count": count}
                              for bucket, count in sorted(counts.items())]}


def freeze_and_save(taxonomy: Taxonomy, path: str | Path) -> Taxonomy:
    """Persist by create-only write so existing and historical versions cannot be rewritten."""
    frozen = freeze_taxonomy(taxonomy)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_payload(frozen)
    payload.update(status="frozen", sha256=frozen.sha256)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2)
        handle.write("\n")
    return frozen


def protected_aggregate_counts(*, taxonomy: Taxonomy, split: str, principal: str, purpose: str,
                               registry: dict, log_path: str | Path, policy: SplitPolicy | None = None,
                               candidate_id: str | None = None, split_hash: str | None = None) -> dict:
    """Classify internally, returning only bucket aggregates for the frozen protected probe.

    The R52 guard logs this as ``protected_aggregate``; this function never returns row details.
    Final-eval rows remain unavailable through the guard.
    """
    if taxonomy.status != "frozen":
        raise ValueError("protected aggregate counts require a frozen taxonomy")
    rows = read_split_rows(split, principal=principal, purpose=purpose, registry=registry,
                           log_path=Path(log_path), policy=policy, candidate_id=candidate_id,
                           split_hash=split_hash, output_scope="protected_aggregate")
    summary = preview_taxonomy(rows, taxonomy)
    return {"taxonomy_id": taxonomy.taxonomy_id, "taxonomy_revision": taxonomy.revision,
            "taxonomy_sha256": taxonomy.sha256, "split": split, "row_count": summary["row_count"],
            "assigned_count": summary["assigned_count"],
            "ambiguous_count": len(summary["ambiguous_row_ids"]),
            "unassigned_count": len(summary["unassigned_row_ids"]),
            "bucket_counts": summary["bucket_counts"]}


def full_bucket_grid(taxonomy: Taxonomy) -> list[dict]:
    """Return the explicit bucket universe; zero-count buckets remain distinguishable from missing data."""
    return [dict(zip(AXES, values)) for values in itertools.product(*(dict(taxonomy.domains)[axis] for axis in AXES))]


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("taxonomy", type=Path, help="JSON taxonomy definition to preview")
    parser.add_argument("rows", type=Path, help="JSONL rows (caller must already be authorized)")
    args = parser.parse_args()
    raw = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    taxonomy = Taxonomy.draft(raw["taxonomy_id"], raw["domains"])
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(preview_taxonomy(rows, taxonomy), indent=2, sort_keys=True))


if __name__ == "__main__":
    _cli()
