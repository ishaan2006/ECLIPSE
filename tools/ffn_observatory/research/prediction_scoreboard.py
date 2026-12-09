"""F101 prediction scoreboard: committed predicted ranges versus observed values.

Every committed prediction produces exactly one row. Misses, failed experiments and inconclusive experiments are kept
in the output and are never removed; they are counted separately from hits. Hit rate uses only resolved predictions
(hit + miss). Calibration is computed only from predictions that carry a predicted_probability and resolved to hit or
miss; otherwise it reports that no probabilities exist. All numbers are [host] arithmetic over the given inputs.

Prediction object: prediction_id, experiment_id, metric, predicted_low <= predicted_high, committed_commit,
optional predicted_probability in [0, 1] (probability that the observed value falls in the range).

Observation object (per experiment_id): status in complete/failed/inconclusive/not_run, metrics {name: number},
optional inconclusive_reason, optional artifacts {metric: {path, sha256, metric}} linking each observed value to the
file it was read from.

Commitment rule (R101): a prediction counts only when its hypothesis.md is committed in git, the committed bytes equal
the bytes that were scored, and the hypothesis commit is a strict ancestor of the first commit that added the results.
Any prediction that fails this rule is kept as status "unverified_commitment", shows no observed value and is excluded
from the hit rate. Non-finite observed values (NaN, inf) are inconclusive, never a miss.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

OBSERVATION_STATUSES = ("complete", "failed", "inconclusive", "not_run")
UNCOMMITTED = "uncommitted"
FULL_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
GIT_TIMEOUT_SECONDS = 60
PREDICTION_PATTERN = re.compile(r"\[prediction\]\s*(.+)", re.IGNORECASE)


def _prediction_lines(hypothesis_path: Path, experiment_id: str, committed_commit: str) -> list[dict]:
    """Read explicit [prediction] lines; ranges like `5 to 12 rows` are normalized to a metric."""
    predictions = []
    for number, line in enumerate(hypothesis_path.read_text(encoding="utf-8").splitlines(), start=1):
        match = PREDICTION_PATTERN.search(line)
        if not match and re.search(r"\[(?:mine|v2|paper(?::\s*\d+)?)\]", line, re.IGNORECASE):
            match = re.search(r"\[(?:mine|v2|paper(?::\s*\d+)?)\].*", line, re.IGNORECASE)
        if not match:
            continue
        body = match.group(1) if match.lastindex else match.group(0)
        values = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:to|[-–])\s*(-?\d+(?:\.\d+)?)", body, re.IGNORECASE)
        point = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:rows?|points?|%)", body, re.IGNORECASE)
        if values:
            low, high = float(values.group(1)), float(values.group(2))
        elif point:
            low = high = float(point.group(1))
        else:
            continue
        metric_match = re.search(
            r"(accuracy|loss|rows?|points?|cycles?|fallback rate|clamp count)", body, re.IGNORECASE
        )
        metric = (metric_match.group(1).casefold() if metric_match else "prediction_value").replace(" ", "_")
        predictions.append(
            {
                "prediction_id": f"{experiment_id}:{number}",
                "experiment_id": experiment_id,
                "metric": metric,
                "predicted_low": min(low, high),
                "predicted_high": max(low, high),
                "committed_commit": committed_commit,
                "source": f"{hypothesis_path.as_posix()}:{number}",
                "prediction_text": body.strip(),
            }
        )
    return predictions


def _git(repository_root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repository_root), *arguments],
        check=False,
        capture_output=True,
        timeout=GIT_TIMEOUT_SECONDS,
    )


def _git_lines(repository_root: Path, *arguments: str) -> list[str]:
    completed = _git(repository_root, *arguments)
    if completed.returncode != 0:
        return []
    return [line for line in completed.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]


def _relative_posix(repository_root: Path, path: Path) -> str:
    return path.relative_to(repository_root).as_posix()


def _sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hypothesis_commitment(
    repository_root: Path,
    committed_commit: str,
    hypothesis_relative_path: str,
    results_relative_paths: Sequence[str],
) -> str | None:
    """Return None when the prediction is verified, otherwise the reason it is not [host].

    Checks, in order: the commit is a full hash that exists; hypothesis.md at that commit has the same bytes as the
    working-tree file that was scored (no edits since the commit); results exist and their first committing commit
    is a strict descendant of the hypothesis commit. Git is queried read-only.
    """
    repository_root = Path(repository_root)
    if committed_commit == UNCOMMITTED or not committed_commit:
        return "hypothesis.md has no git commit (uncommitted or untracked)"
    if not FULL_COMMIT_PATTERN.match(committed_commit):
        return f"committed_commit {committed_commit!r} is not a full lowercase commit hash"
    if _git(repository_root, "cat-file", "-t", committed_commit).stdout.strip() != b"commit":
        return f"commit {committed_commit} not found in this repository"
    committed_bytes = _git(repository_root, "show", f"{committed_commit}:{hypothesis_relative_path}")
    if committed_bytes.returncode != 0:
        return f"{hypothesis_relative_path} is absent at commit {committed_commit}"
    working_bytes = (repository_root / hypothesis_relative_path).read_bytes()
    if committed_bytes.stdout != working_bytes:
        return f"{hypothesis_relative_path} bytes differ from commit {committed_commit} (edited after commit)"
    if not results_relative_paths:
        return None
    first_results_commits = _git_lines(
        repository_root, "log", "--format=%H", "--reverse", "--", *results_relative_paths
    )
    if not first_results_commits:
        return "observed results are not committed, so the prediction cannot be shown to precede them"
    first_results_commit = first_results_commits[0]
    is_strict_ancestor = (
        committed_commit != first_results_commit
        and _git(repository_root, "merge-base", "--is-ancestor", committed_commit, first_results_commit).returncode == 0
    )
    if not is_strict_ancestor:
        return (
            f"hypothesis commit {committed_commit} is not an ancestor of the first results commit "
            f"{first_results_commit} (prediction not proven to precede results)"
        )
    return None


def load_experiment_scoreboard(repository_root: Path) -> dict:
    """Load hypotheses and observed metric rows from experiment results files (read-only).

    Every prediction is verified against git (see verify_hypothesis_commitment). Each observed metric is linked to
    the results file it was read from, with that file's sha256.
    """
    repository_root = Path(repository_root)
    predictions, observations, commitment_failures = [], {}, {}
    experiments = repository_root / "experiments"
    if not experiments.is_dir():
        return build_prediction_scoreboard([], {})
    for folder in sorted(path for path in experiments.iterdir() if path.is_dir()):
        hypothesis = folder / "hypothesis.md"
        result_files: list[Path] = []
        committed_commit = UNCOMMITTED
        if hypothesis.is_file():
            last_commits = _git_lines(
                repository_root, "log", "-1", "--format=%H", "--", _relative_posix(repository_root, hypothesis)
            )
            committed_commit = last_commits[0] if last_commits else UNCOMMITTED
            predictions.extend(_prediction_lines(hypothesis, folder.name, committed_commit))
        metrics, artifacts, status = {}, {}, "not_run"
        result_json = folder / "results.json"
        if result_json.is_file():
            result_files.append(result_json)
            payload = json.loads(result_json.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                raw_metrics = payload.get("metrics", {})
                if isinstance(raw_metrics, dict):
                    for metric_name, value in raw_metrics.items():
                        metrics[metric_name] = value
                        artifacts[metric_name] = _artifact_link(repository_root, result_json, metric_name)
                status = payload.get("status", "complete")
        for result_csv in sorted(folder.glob("results*.csv")):
            result_files.append(result_csv)
            with result_csv.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                metric = row.get("metric") or row.get("name") or row.get("measure")
                value = row.get("value") or row.get("result") or row.get("actual")
                if metric and value:
                    try:
                        numeric = float(value)
                    except ValueError:
                        continue
                    metrics[metric] = numeric
                    artifacts[metric] = _artifact_link(repository_root, result_csv, metric)
                    if metric in {"rows", "row", "points", "point"}:
                        metrics["prediction_value"] = numeric
                        artifacts["prediction_value"] = _artifact_link(repository_root, result_csv, metric)
            if rows:
                status = "complete"
        if hypothesis.is_file():
            reason = verify_hypothesis_commitment(
                repository_root,
                committed_commit,
                _relative_posix(repository_root, hypothesis),
                [_relative_posix(repository_root, path) for path in result_files],
            )
            if reason is not None:
                commitment_failures[folder.name] = reason
        if metrics or status != "not_run":
            observations[folder.name] = {"status": status, "metrics": metrics, "artifacts": artifacts}
    scoreboard = build_prediction_scoreboard(predictions, observations, commitment_failures=commitment_failures)
    for row, prediction in zip(scoreboard["rows"], predictions):
        row["source"] = prediction["source"]
        row["prediction_text"] = prediction["prediction_text"]
    return scoreboard


def _artifact_link(repository_root: Path, path: Path, metric: str) -> dict:
    return {"path": _relative_posix(repository_root, path), "sha256": _sha256_of_file(path), "metric": metric}


def _require_number(value: object, field_name: str, prediction_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"prediction {prediction_id!r}: {field_name} must be a number, got {value!r}")
    return float(value)


def _validate_prediction(prediction: Mapping[str, object]) -> dict:
    prediction_id = prediction.get("prediction_id")
    if not isinstance(prediction_id, str) or not prediction_id:
        raise ValueError(f"prediction_id must be a non-empty string, got {prediction_id!r}")
    for field_name in ("experiment_id", "metric", "committed_commit"):
        if not isinstance(prediction.get(field_name), str) or not prediction[field_name]:
            raise ValueError(f"prediction {prediction_id!r}: {field_name} must be a non-empty string")
    low = _require_number(prediction.get("predicted_low"), "predicted_low", prediction_id)
    high = _require_number(prediction.get("predicted_high"), "predicted_high", prediction_id)
    if low > high:
        raise ValueError(f"prediction {prediction_id!r}: predicted_low {low} is above predicted_high {high}")
    probability = prediction.get("predicted_probability")
    if probability is not None:
        probability = _require_number(probability, "predicted_probability", prediction_id)
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"prediction {prediction_id!r}: predicted_probability {probability} is outside [0, 1]")
    return {
        "prediction_id": prediction_id,
        "experiment_id": prediction["experiment_id"],
        "metric": prediction["metric"],
        "predicted_low": low,
        "predicted_high": high,
        "committed_commit": prediction["committed_commit"],
        "predicted_probability": probability,
    }


def _score_one(
    prediction: dict,
    observation: Mapping[str, object] | None,
    commitment_failure: str | None,
) -> dict:
    row = {key: prediction[key] for key in prediction}
    artifacts = observation.get("artifacts", {}) if observation is not None else {}
    row["observed_artifact"] = artifacts.get(prediction["metric"]) if isinstance(artifacts, Mapping) else None
    if commitment_failure is not None:
        row.update(status="unverified_commitment", observed_value=None, reason=commitment_failure)
        return row
    if observation is None or observation.get("status") == "not_run":
        row.update(status="not_run", observed_value=None, reason="no observation recorded")
        return row
    status = observation.get("status")
    if status not in OBSERVATION_STATUSES:
        raise ValueError(f"experiment {prediction['experiment_id']!r}: unknown status {status!r}")
    if status == "failed":
        row.update(status="failed_experiment", observed_value=None, reason="experiment failed")
        return row
    if status == "inconclusive":
        reason = observation.get("inconclusive_reason", "no reason recorded")
        row.update(status="inconclusive", observed_value=None, reason=str(reason))
        return row
    metrics = observation.get("metrics", {})
    if not isinstance(metrics, Mapping) or prediction["metric"] not in metrics:
        row.update(status="inconclusive", observed_value=None, reason="metric missing from completed experiment")
        return row
    observed = _require_number(metrics[prediction["metric"]], "observed metric", prediction["prediction_id"])
    if not math.isfinite(observed):
        row.update(status="inconclusive", observed_value=None, reason=f"observed value {observed} is not finite")
        return row
    within = prediction["predicted_low"] <= observed <= prediction["predicted_high"]
    row.update(status="hit" if within else "miss", observed_value=observed, reason="")
    return row


def _calibration(rows: Sequence[dict]) -> dict:
    resolved = [row for row in rows if row["status"] in ("hit", "miss") and row["predicted_probability"] is not None]
    if not any(row["predicted_probability"] is not None for row in rows):
        return {"status": "no_probabilities", "brier_score": None}
    if not resolved:
        return {"status": "no_resolved_probabilities", "brier_score": None}
    squared_errors = [
        (row["predicted_probability"] - (1.0 if row["status"] == "hit" else 0.0)) ** 2 for row in resolved
    ]
    return {
        "status": "computed",
        "brier_score": sum(squared_errors) / len(squared_errors),
        "resolved_predictions_with_probability": len(resolved),
    }


def build_prediction_scoreboard(
    predictions: Sequence[Mapping[str, object]],
    observations: Mapping[str, Mapping[str, object]],
    *,
    commitment_failures: Mapping[str, str] | None = None,
) -> dict:
    """Score every prediction; the output always has one row per input prediction, in input order.

    commitment_failures maps experiment_id to the reason its predictions are not verified. Such rows are kept with
    status "unverified_commitment" and are excluded from the hit rate.
    """
    failures = dict(commitment_failures or {})
    validated = [_validate_prediction(prediction) for prediction in predictions]
    prediction_ids = [prediction["prediction_id"] for prediction in validated]
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("prediction_id values must be unique")
    rows = [
        _score_one(prediction, observations.get(prediction["experiment_id"]), failures.get(prediction["experiment_id"]))
        for prediction in validated
    ]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    hits = counts.get("hit", 0)
    misses = counts.get("miss", 0)
    return {
        "rows": rows,
        "summary": {
            "total_predictions": len(rows),
            "status_counts": dict(sorted(counts.items())),
            "hit_rate": hits / (hits + misses) if hits + misses else None,
        },
        "calibration": _calibration(rows),
    }
