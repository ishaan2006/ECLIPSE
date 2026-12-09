"""F109 claim checker: "N/M" and "N rows" claims in a plan document, checked against a linked results file.

A claim is linked only when its own line names a results file in backticks, for example:
    The gate passed 17/20 prompts (see `results/gate.csv`).
  * "N/M"   -> M must equal the number of data rows in the file, and N must not exceed M.
  * "N rows" -> N must equal the number of data rows in the file.
Data rows: .csv excludes the header row; .jsonl counts non-blank lines.
Statuses: verified, wrong_denominator, wrong_numerator, wrong_row_count, unverified (no link on the line),
linked_file_missing, unsupported_link (path outside the root or unsupported file type).
A numeric claim that is not linked is never assumed correct: it is reported as unverified.
All counts are [host] counts of the named file.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

FRACTION_PATTERN = re.compile(r"(?<![\w./-])(\d+)\s*/\s*(\d+)(?![\w/]|\.\d)")
ROWS_PATTERN = re.compile(r"(?<![\w./-])(\d+)\s+rows?\b")
LINKED_PATH_PATTERN = re.compile(r"`([^`\s]+\.(?:csv|jsonl|json|md))`")
MAXIMUM_CLAIM_TEXT_CHARACTERS = 200


@dataclass(frozen=True)
class _Claim:
    line_number: int
    kind: str
    numerator: int
    denominator: int | None
    line_text: str
    linked_paths: tuple[str, ...]


def _extract_claims_from_line(line_number: int, line_text: str) -> list[_Claim]:
    linked_paths = tuple(LINKED_PATH_PATTERN.findall(line_text))
    claims: list[_Claim] = []
    for match in FRACTION_PATTERN.finditer(line_text):
        claims.append(
            _Claim(line_number, "fraction", int(match.group(1)), int(match.group(2)), line_text, linked_paths)
        )
    for match in ROWS_PATTERN.finditer(line_text):
        claims.append(_Claim(line_number, "rows", int(match.group(1)), None, line_text, linked_paths))
    return claims


def extract_claims(document_text: str) -> list[_Claim]:
    claims: list[_Claim] = []
    for line_number, line_text in enumerate(document_text.splitlines(), start=1):
        claims.extend(_extract_claims_from_line(line_number, line_text))
    return claims


def _count_data_rows(results_path: Path) -> int | None:
    """Return the data-row count for a supported file type, or None when the type is unsupported."""
    if results_path.suffix == ".csv":
        with results_path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
        return max(len(rows) - 1, 0)
    if results_path.suffix == ".jsonl":
        with results_path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    if results_path.suffix == ".json":
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        return len(payload) if isinstance(payload, list) else None
    if results_path.suffix == ".md":
        text = results_path.read_text(encoding="utf-8")
        fractions = re.findall(r"(?<![\w./-])(\d+)\s*/\s*(\d+)(?![\w/]|\.\d)", text)
        if fractions:
            return max(int(denominator) for _, denominator in fractions)
    return None


def _result_for_claim(claim: _Claim, repository_root: Path) -> dict:
    base = {
        "line": claim.line_number,
        "kind": claim.kind,
        "numerator": claim.numerator,
        "denominator": claim.denominator,
        "claim_text": claim.line_text.strip()[:MAXIMUM_CLAIM_TEXT_CHARACTERS],
        "linked_path": None,
        "file_row_count": None,
    }
    if not claim.linked_paths:
        return {**base, "status": "unlinked", "reason": "no linked results file on this line"}
    linked_path = claim.linked_paths[0]
    base["linked_path"] = linked_path
    resolved = (repository_root / linked_path).resolve()
    if repository_root.resolve() not in resolved.parents:
        return {**base, "status": "unsupported_link", "reason": "linked path is outside the repository root"}
    if not resolved.is_file():
        return {**base, "status": "unlinked", "reason": "linked results file does not exist"}
    row_count = _count_data_rows(resolved)
    if row_count is None:
        return {**base, "status": "unlinked", "reason": "linked file type cannot be counted"}
    base["file_row_count"] = row_count
    if claim.kind == "rows":
        if claim.numerator != row_count:
            return {
                **base,
                "status": "wrong_row_count",
                "reason": f"claim says {claim.numerator}, file has {row_count}",
            }
        return {**base, "status": "verified", "reason": ""}
    assert claim.denominator is not None
    if claim.denominator != row_count:
        return {
            **base,
            "status": "wrong_denominator",
            "reason": f"claim denominator {claim.denominator}, file has {row_count} rows",
        }
    if claim.numerator > claim.denominator:
        return {**base, "status": "wrong_numerator", "reason": "numerator exceeds denominator"}
    return {**base, "status": "verified", "reason": ""}


def check_claims_in_document(document_path: Path, repository_root: Path) -> list[dict]:
    """Check every "N/M" and "N rows" claim in the document; one result per claim, in document order."""
    claims = extract_claims(document_path.read_text(encoding="utf-8"))
    results = []
    for claim in claims:
        result = _result_for_claim(claim, repository_root)
        if result["status"] == "unverified" or result["status"] in {"linked_file_missing", "unsupported_link"}:
            result["status"] = "unlinked"
        results.append(result)
    return results


NUMBER_PATTERN = re.compile(r"(?<![\w.-])-?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w/]|\.\d)")
TAG_PATTERN = re.compile(r"\[(?:v2|mine|paper(?::\s*\d+)?)\]")


def audit_all_numbers(document_path: Path, repository_root: Path) -> list[dict]:
    """Return an entry for each quantitative numeric token on tagged lines; missing result links are unlinked."""
    text = document_path.read_text(encoding="utf-8")
    linked = check_claims_in_document(document_path, repository_root)
    by_line: dict[int, list[dict]] = {}
    for claim in linked:
        by_line.setdefault(claim["line"], []).append(claim)
    output = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        tags = TAG_PATTERN.findall(line)
        if not tags or re.search(r"\b(?:ln|log|section|stage|round|layer|step|source)\s*\d+", line, re.IGNORECASE):
            continue
        quantitative = bool(
            re.search(
                r"(?:\d+(?:,\d{3})*(?:\.\d+)?%?\s*/\s*\d+|\d+(?:,\d{3})*(?:\.\d+)?\s*(?:rows?|points?|%|params?|tokens?|layers?|experts?|cycles?|iterations?|hours?|minutes?|seconds?|x\b))",
                line,
                re.IGNORECASE,
            )
        )
        if not quantitative:
            continue
        linked_path = None
        for candidate in LINKED_PATH_PATTERN.findall(line):
            resolved = (Path(repository_root) / candidate).resolve()
            if Path(repository_root).resolve() in resolved.parents and resolved.is_file():
                linked_path = candidate
                break
        numeric_claims = by_line.get(line_number, [])
        for match in NUMBER_PATTERN.finditer(line):
            number_text = match.group(0)
            candidates = [
                claim
                for claim in numeric_claims
                if str(claim["numerator"]) in number_text
                or (claim["denominator"] is not None and str(claim["denominator"]) in number_text)
            ]
            linked_claim = candidates[0] if candidates else None
            output.append(
                {
                    "line": line_number,
                    "number": number_text,
                    "tag": tags[0],
                    "status": linked_claim["status"] if linked_claim else ("linked" if linked_path else "unlinked"),
                    "linked_path": linked_claim["linked_path"] if linked_claim else linked_path,
                    "claim_text": line.strip()[:MAXIMUM_CLAIM_TEXT_CHARACTERS],
                }
            )
    return output
