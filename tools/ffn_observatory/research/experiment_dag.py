"""F98 experiment DAG view: flags from structured metadata only.

Each experiment folder under <repository>/experiments/ may declare its metadata in one of two places:
  * a fenced ```json block in hypothesis.md whose object has the key "experiment_metadata", or
  * a top-level "experiment_metadata" key in results.json.
  * a top-level "experiment_metadata" key in results.csv (JSON encoded in a metadata column).
Prose is never parsed for dependencies. A folder with no metadata is flagged, not guessed at.

Metadata object (all keys required except "evidence", which defaults to an empty list):
  experiment_id: str, status: one of planned/running/complete/failed/inconclusive,
  prerequisites: [experiment_id, ...],
  evidence: [{"path": repository-relative path, "sha256": hex digest recorded when the result was used}]

Flags: cycle, missing_prerequisite, missing_evidence, stale_evidence, missing_metadata.
Malformed metadata raises ValueError naming the folder (fail fast). Numbers here are [host].
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

METADATA_KEY = "experiment_metadata"
ALLOWED_STATUSES = ("planned", "running", "complete", "failed", "inconclusive")
_JSON_BLOCK_PATTERN = re.compile(r"```json[ \t]*\n(.*?)\n```", re.DOTALL)
_HEX_DIGEST_LENGTH = 64


def _parse_metadata_object(metadata: object, source_description: str) -> dict:
    if not isinstance(metadata, dict):
        raise TypeError(f"{source_description}: {METADATA_KEY} must be an object")
    experiment_id = metadata.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id:
        raise ValueError(f"{source_description}: experiment_id must be a non-empty string")
    status = metadata.get("status")
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"{source_description}: status {status!r} is not one of {ALLOWED_STATUSES}")
    prerequisites = metadata.get("prerequisites")
    if not isinstance(prerequisites, list) or not all(isinstance(item, str) for item in prerequisites):
        raise ValueError(f"{source_description}: prerequisites must be a list of experiment ids")
    evidence = metadata.get("evidence", [])
    if not isinstance(evidence, list):
        raise TypeError(f"{source_description}: evidence must be a list")
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise TypeError(f"{source_description}: each evidence entry needs a string path")
        digest = item.get("sha256")
        if not isinstance(digest, str) or len(digest) != _HEX_DIGEST_LENGTH:
            raise ValueError(f"{source_description}: evidence {item['path']!r} needs a 64-character sha256")
    return {
        "experiment_id": experiment_id,
        "status": status,
        "prerequisites": list(prerequisites),
        "evidence": [{"path": item["path"], "sha256": item["sha256"]} for item in evidence],
    }


def _metadata_from_hypothesis(hypothesis_path: Path) -> dict | None:
    text = hypothesis_path.read_text(encoding="utf-8")
    found: list[dict] = []
    for block in _JSON_BLOCK_PATTERN.findall(text):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError as error:
            raise ValueError(f"{hypothesis_path}: malformed json block: {error}") from error
        if isinstance(payload, dict) and METADATA_KEY in payload:
            found.append(payload[METADATA_KEY])
    if len(found) > 1:
        raise ValueError(f"{hypothesis_path}: more than one {METADATA_KEY} block")
    if not found:
        return None
    return _parse_metadata_object(found[0], str(hypothesis_path))


def _metadata_from_results(results_path: Path) -> dict | None:
    if results_path.suffix == ".csv":
        with results_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                raw = row.get(METADATA_KEY)
                if not raw:
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{results_path}: malformed {METADATA_KEY} JSON: {error}") from error
                return _parse_metadata_object(payload, str(results_path))
        return None
    try:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{results_path}: malformed json: {error}") from error
    if not isinstance(payload, dict) or METADATA_KEY not in payload:
        return None
    return _parse_metadata_object(payload[METADATA_KEY], str(results_path))


def _load_folder_metadata(folder: Path) -> dict | None:
    hypothesis_path = folder / "hypothesis.md"
    results_path = folder / "results.json"
    from_hypothesis = _metadata_from_hypothesis(hypothesis_path) if hypothesis_path.exists() else None
    from_results = _metadata_from_results(results_path) if results_path.exists() else None
    if from_hypothesis is not None and from_results is not None:
        raise ValueError(f"{folder}: metadata appears in both hypothesis.md and results.json")
    return from_hypothesis if from_hypothesis is not None else from_results


def _reachable_from(start: str, adjacency: dict[str, list[str]]) -> set[str]:
    seen: set[str] = set()
    frontier = list(adjacency[start])
    while frontier:
        node = frontier.pop()
        if node in seen:
            continue
        seen.add(node)
        frontier.extend(adjacency[node])
    return seen


def _find_cycles(adjacency: dict[str, list[str]]) -> list[list[str]]:
    """Return each group of experiments that lie on a common cycle (small graphs: reachability per node)."""
    reachable = {node: _reachable_from(node, adjacency) for node in adjacency}
    groups: set[tuple[str, ...]] = set()
    for node in adjacency:
        if node not in reachable[node]:
            continue
        group = sorted(other for other in reachable[node] if node in reachable[other] or other == node)
        groups.add(tuple(group))
    return [list(group) for group in sorted(groups)]


def build_experiment_dag(repository_root: Path) -> dict:
    """Build nodes, edges (prerequisite -> dependent) and flags from every experiments/<folder>."""
    experiments_directory = repository_root / "experiments"
    if not experiments_directory.is_dir():
        return {"nodes": [], "edges": [], "flags": []}
    nodes: dict[str, dict] = {}
    flags: list[dict] = []
    for folder in sorted(path for path in experiments_directory.iterdir() if path.is_dir()):
        metadata = _load_folder_metadata(folder)
        if metadata is None:
            flags.append({"kind": "missing_metadata", "experiment_folder": folder.name})
            continue
        experiment_id = metadata["experiment_id"]
        if experiment_id in nodes:
            raise ValueError(f"{folder}: experiment_id {experiment_id!r} is declared twice")
        nodes[experiment_id] = {"experiment_folder": folder.name, **metadata}

    edges: list[list[str]] = []
    blocked_by: dict[str, list[str]] = {experiment_id: [] for experiment_id in nodes}
    adjacency: dict[str, list[str]] = {experiment_id: [] for experiment_id in nodes}
    for experiment_id in sorted(nodes):
        for prerequisite_id in nodes[experiment_id]["prerequisites"]:
            if prerequisite_id not in nodes:
                flags.append(
                    {"kind": "missing_prerequisite", "experiment_id": experiment_id, "prerequisite_id": prerequisite_id}
                )
                continue
            edges.append([prerequisite_id, experiment_id])
            blocked_by[experiment_id].append(prerequisite_id)
            adjacency[prerequisite_id].append(experiment_id)

    for component in _find_cycles(adjacency):
        flags.append({"kind": "cycle", "experiment_ids": component})

    for experiment_id in sorted(nodes):
        for evidence in nodes[experiment_id]["evidence"]:
            evidence_path = repository_root / evidence["path"]
            if not evidence_path.is_file():
                flags.append({"kind": "missing_evidence", "experiment_id": experiment_id, "path": evidence["path"]})
                continue
            actual_digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
            if actual_digest != evidence["sha256"]:
                flags.append({"kind": "stale_evidence", "experiment_id": experiment_id, "path": evidence["path"]})

    gate_results: list[dict] = []
    for folder in sorted(path for path in experiments_directory.iterdir() if path.is_dir()):
        for result_name in ("results.json", "results.csv", "results.md"):
            result_path = folder / result_name
            if not result_path.is_file():
                continue
            try:
                if result_path.suffix == ".json":
                    payload = json.loads(result_path.read_text(encoding="utf-8"))
                    gates = payload.get("gates", []) if isinstance(payload, dict) else []
                elif result_path.suffix == ".csv":
                    with result_path.open(newline="", encoding="utf-8") as handle:
                        rows = list(csv.DictReader(handle))
                    gates = [row for row in rows if row.get("gate") or row.get("gate_name")]
                else:
                    gates = []
            except (json.JSONDecodeError, OSError):
                continue
            for gate in gates:
                gate_results.append(
                    {
                        "experiment_folder": folder.name,
                        "result_file": str(result_path.relative_to(repository_root)),
                        "gate": gate,
                    }
                )
    return {
        "nodes": [
            {
                "experiment_id": experiment_id,
                "experiment_folder": nodes[experiment_id]["experiment_folder"],
                "status": nodes[experiment_id]["status"],
                "prerequisites": nodes[experiment_id]["prerequisites"],
                "blocked_by": sorted(blocked_by[experiment_id]),
            }
            for experiment_id in sorted(nodes)
        ],
        "edges": sorted(edges),
        "gates": gate_results,
        "flags": flags,
    }
