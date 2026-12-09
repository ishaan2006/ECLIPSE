"""R122 development bookmark -> verified minimal pair -> exploratory pool pipeline [host]."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from tools.ffn_observatory.research.minimal_pairs import (
    ALL_TRANSFORMATION_IDS,
    SourceRow,
    generate_minimal_pairs,
    protected_fingerprints_from_rows,
    row_content_fingerprint,
)

PIPELINE_VERSION = "r122-v1"
EXPLORATORY_ROLE = "exploratory_probe"
ALLOWED_ROLES = frozenset({"development", "selection"})
PROTECTED_ROLES = frozenset({"probe", "final_eval", "protected"})


@dataclass(frozen=True)
class Bookmark:
    row_id: str
    content_sha256: str
    dataset_version: str
    split_role: str
    reason: str
    source_run_id: str | None = None


@dataclass(frozen=True)
class PoolEntry:
    row_id: str
    parent_row_id: str
    parent_content_sha256: str
    dataset_version: str
    source_split_role: str
    split_role: str
    transformation_id: str
    transformation_version: str
    generator_version_hash: str
    seed: int
    user_text: str
    calc_expression: str
    answer_text: str
    changed_span: tuple[int, int] | None
    pair_id: str
    gold_answer_source: str


class BookmarkRefused(PermissionError):
    """A source row is protected, invalid, or not from a permitted development role."""


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def bookmark_row(row: SourceRow, *, dataset_version: str, reason: str,
                 source_run_id: str | None = None) -> Bookmark:
    if row.split_role in PROTECTED_ROLES or row.split_role not in ALLOWED_ROLES:
        raise BookmarkRefused(f"row {row.row_id!r} with split role {row.split_role!r} cannot be bookmarked")
    if not row.row_id or not dataset_version or not reason.strip():
        raise ValueError("row_id, dataset_version, and a nonempty reason are required")
    return Bookmark(row.row_id, row_content_fingerprint(row.user_text, row.calc_expression),
                    dataset_version, row.split_role, reason, source_run_id)


def build_exploratory_pool(rows: Iterable[SourceRow], *, bookmarks: Iterable[Bookmark],
                           dataset_version: str, seed: int,
                           protected_rows: Iterable[SourceRow] = (),
                           transformation_ids: Iterable[str] = ALL_TRANSFORMATION_IDS,
                           pairs_per_transformation: int = 1) -> dict:
    """Build versioned exploratory records. Caller supplies permitted source rows and protected hashes/rows.

    `protected_rows` should be populated only through the authorized duplicate service; this function never opens
    protected split files. Frozen R51 manifests are not accepted as output destinations and remain untouched.
    """
    source_rows = tuple(rows)
    bookmark_records = tuple(bookmarks)
    if not dataset_version:
        raise ValueError("dataset_version must be nonempty")
    if not source_rows or not bookmark_records:
        raise ValueError("at least one development source row and bookmark are required")
    by_id = {row.row_id: row for row in source_rows}
    if len(by_id) != len(source_rows):
        raise ValueError("source row ids must be unique")
    marked: list[SourceRow] = []
    for bookmark in bookmark_records:
        if bookmark.dataset_version != dataset_version:
            raise ValueError(f"bookmark {bookmark.row_id!r} dataset version mismatch")
        row = by_id.get(bookmark.row_id)
        if row is None:
            raise ValueError(f"bookmark row {bookmark.row_id!r} is absent from supplied source rows")
        if row.split_role in PROTECTED_ROLES or row.split_role not in ALLOWED_ROLES:
            raise BookmarkRefused(f"row {row.row_id!r} with split role {row.split_role!r} cannot seed a pool")
        if row_content_fingerprint(row.user_text, row.calc_expression) != bookmark.content_sha256:
            raise ValueError(f"bookmark row {row.row_id!r} content changed since bookmarking")
        marked.append(row)
    protected = tuple(protected_rows)
    if any(row.split_role not in PROTECTED_ROLES for row in protected):
        raise ValueError("protected_rows may contain only probe/final_eval rows")
    protected_hashes = protected_fingerprints_from_rows(protected)
    pairs = generate_minimal_pairs(marked, seed=seed, transformation_ids=transformation_ids,
                                   pairs_per_transformation=pairs_per_transformation,
                                   protected_fingerprints=protected_hashes)
    bookmarks_by_id = {bookmark.row_id: bookmark for bookmark in bookmark_records}
    entries = []
    for pair in pairs.pairs:
        bookmark = bookmarks_by_id[pair.parent_row_id]
        entries.append(PoolEntry(
            row_id=pair.pair_id, parent_row_id=pair.parent_row_id,
            parent_content_sha256=bookmark.content_sha256, dataset_version=dataset_version,
            source_split_role=pair.source_split_role, split_role=EXPLORATORY_ROLE,
            transformation_id=pair.transformation_id, transformation_version=pair.transformation_version,
            generator_version_hash=pair.generator_version_hash, seed=pair.seed,
            user_text=pair.user_text, calc_expression=pair.calc_expression, answer_text=pair.answer_text,
            changed_span=pair.pair_user_text_span, pair_id=pair.pair_id,
            gold_answer_source=pair.gold_answer_source))
    payload = {
        "schema_version": 1, "pipeline": PIPELINE_VERSION, "dataset_version": dataset_version,
        "pool_role": EXPLORATORY_ROLE, "evidence_class": "exploratory_only_not_held_out",
        "seed": seed, "bookmarks": [asdict(item) for item in bookmark_records],
        "entries": [asdict(item) for item in entries],
        "refusals": [asdict(item) for item in pairs.refusals],
        "source_row_ids": [row.row_id for row in marked],
    }
    payload["pool_sha256"] = _digest(payload)
    return payload


def write_exploratory_pool(pool: dict, output: Path) -> None:
    """Create a new pool file; never overwrite a frozen or existing artifact."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing pool artifact {output}")
    if pool.get("pool_role") != EXPLORATORY_ROLE or pool.get("evidence_class") != "exploratory_only_not_held_out":
        raise ValueError("refusing to serialize a pool without exploratory-only labels")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(pool, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _read_rows(path: Path, role: str) -> list[SourceRow]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        try:
            rows.append(SourceRow(record["row_id"], record["user_text"], record["calc_expression"],
                                  record.get("split_role", role)))
        except KeyError as error:
            raise ValueError(f"input line {number} missing {error.args[0]}") from error
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="permitted development JSONL rows")
    parser.add_argument("--bookmarks", type=Path, required=True, help="JSON array of bookmark records")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new exploratory pool JSON artifact")
    args = parser.parse_args()
    rows = _read_rows(args.rows, "development")
    bookmarks = [Bookmark(**record) for record in json.loads(args.bookmarks.read_text(encoding="utf-8"))]
    pool = build_exploratory_pool(rows, bookmarks=bookmarks, dataset_version=args.dataset_version, seed=args.seed)
    write_exploratory_pool(pool, args.output)
    print(json.dumps({"pool_sha256": pool["pool_sha256"], "entries": len(pool["entries"]),
                      "refusals": len(pool["refusals"]), "result": "[host]"}, sort_keys=True))


if __name__ == "__main__":
    main()
