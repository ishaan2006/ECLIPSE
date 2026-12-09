"""R107 crash signature aggregator: group crashes over a declared run window with secret and address scrubbing.

A crash is a run whose outcome is RUN_OUTCOME_CRASH. Intentional gate vetoes and cancellations are separate outcomes:
they never produce a signature and never count as crashes. Cancelled runs are excluded from the denominator; vetoed
runs are not crashes but were attempted, so they stay in the denominator.

Signature identity is (exception type, innermost bounded stack frames as "normalized path in function"). Line numbers,
exception messages and memory addresses are excluded from the hash because they change with every edit or run. The
scrubbed message of the first occurrence is kept for display only.

Crash rate uses integer basis points (1/100 of a percent) so the threshold comparison is exact. A rate of 15% is
0.15 exactly as 1500 basis points: 3 crashes out of 20 attempted runs is a warning, 2 of 20 is not.

All numbers here are [host] measurements of the crash log text the caller supplies. Nothing here runs a model.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

RUN_OUTCOME_COMPLETED = "completed"
RUN_OUTCOME_CRASH = "crash"
RUN_OUTCOME_GATE_VETO = "gate_veto"
RUN_OUTCOME_CANCELLED = "cancelled"
RUN_OUTCOMES = (RUN_OUTCOME_COMPLETED, RUN_OUTCOME_CRASH, RUN_OUTCOME_GATE_VETO, RUN_OUTCOME_CANCELLED)

CRASH_STATUS_UNKNOWN = "unknown"
CRASH_STATUS_OK = "ok"
CRASH_STATUS_WARNING = "warning"
CRASH_STATUS_VETO = "veto"

UNPARSED_EXCEPTION_TYPE = "<unparsed>"
WHOLE_BASIS_POINTS = 10_000
DEFAULT_WARNING_CRASH_BASIS_POINTS = 1_500
DEFAULT_VETO_CRASH_BASIS_POINTS = 3_000
TOP_SIGNATURES_SURFACED_AT_WARNING = 3
MAXIMUM_SIGNATURE_FRAMES = 8
MAXIMUM_PATH_COMPONENTS = 3
MAXIMUM_FRAME_TEXT_CHARACTERS = 160
MAXIMUM_EXCEPTION_TYPE_CHARACTERS = 120
MAXIMUM_EXAMPLE_MESSAGE_CHARACTERS = 200
MAXIMUM_REDACTED_TEXT_CHARACTERS = 4_000

REDACTED_SECRET = "<redacted>"
REDACTED_TOKEN = "<redacted-token>"
REDACTED_ADDRESS = "<address>"
REDACTED_USER = "<user>"

_FRAME_PATTERN = re.compile(r'^\s*File "(?P<path>.+)", line (?P<line>\d+)(?:, in (?P<function>.+))?$')
_EXCEPTION_PATTERN = re.compile(r"^(?P<type>[A-Za-z_][\w.]*)(?::\s?(?P<message>.*))?$")
_TRACEBACK_HEADER = "Traceback (most recent call last):"

# Order matters: bearer and key=value rules run before generic token shapes so the value is not left behind.
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd|pwd|credential|authorization)"
    r"(\"?\s*[:=]\s*)(\"?)([^\s\"',;]+)"
)
_URL_CREDENTIAL_PATTERN = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@")
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
_PREFIXED_TOKEN_PATTERN = re.compile(r"\b(?:sk|hf|ghp|gho|ghs|glpat|xox[abpr])[-_][A-Za-z0-9_-]{12,}")
_AWS_KEY_PATTERN = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_POSIX_HOME_PATTERN = re.compile(r"/(Users|home)/[^/\s\"']+")
_WINDOWS_HOME_PATTERN = re.compile(r"(?i)[A-Z]:\\+Users\\+[^\\\s\"']+")
_ADDRESS_PATTERN = re.compile(r"\b0x[0-9a-fA-F]{4,16}\b")


def scrub_sensitive_text(text: str) -> str:
    """Remove credentials, user home names and memory addresses from text, bounded to a fixed length.

    The output is safe to store in signatures and reports. Secrets are replaced by markers, never truncated into
    a partial value. The result is capped so one huge message cannot dominate a report.
    """
    if not isinstance(text, str):
        raise TypeError(f"scrub_sensitive_text expects str, got {type(text).__name__}")
    scrubbed = text[:MAXIMUM_REDACTED_TEXT_CHARACTERS]
    scrubbed = _URL_CREDENTIAL_PATTERN.sub(lambda match: f"{match.group(1)}{REDACTED_SECRET}@", scrubbed)
    scrubbed = _BEARER_PATTERN.sub(f"Bearer {REDACTED_SECRET}", scrubbed)
    scrubbed = _SECRET_ASSIGNMENT_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}{match.group(3)}{REDACTED_SECRET}", scrubbed
    )  # group 2 keeps the separator, group 3 keeps an opening quote; the value itself is replaced
    scrubbed = _JWT_PATTERN.sub(REDACTED_TOKEN, scrubbed)
    scrubbed = _PREFIXED_TOKEN_PATTERN.sub(REDACTED_TOKEN, scrubbed)
    scrubbed = _AWS_KEY_PATTERN.sub(REDACTED_TOKEN, scrubbed)
    scrubbed = _POSIX_HOME_PATTERN.sub(lambda match: f"/{match.group(1)}/{REDACTED_USER}", scrubbed)
    scrubbed = _WINDOWS_HOME_PATTERN.sub(f"C:\\\\Users\\\\{REDACTED_USER}", scrubbed)
    scrubbed = _ADDRESS_PATTERN.sub(REDACTED_ADDRESS, scrubbed)
    return scrubbed


def normalize_frame_path(raw_path: str) -> str:
    """Return the last MAXIMUM_PATH_COMPONENTS components of a scrubbed path, using forward slashes."""
    scrubbed = scrub_sensitive_text(raw_path).replace("\\", "/")
    components = [component for component in scrubbed.split("/") if component not in ("", ".")]
    return "/".join(components[-MAXIMUM_PATH_COMPONENTS:])


@dataclass(frozen=True)
class ParsedCrash:
    """One crash after normalization. `frames` are innermost-last and already capped; line numbers are dropped."""

    exception_type: str
    frames: tuple[str, ...]
    omitted_outer_frame_count: int
    example_message: str


def parse_python_traceback(traceback_text: str) -> ParsedCrash:
    """Parse the final exception block of a Python traceback. Missing exception lines give UNPARSED_EXCEPTION_TYPE.

    Chained tracebacks ("During handling ...") are reduced to their final block, which is the exception that
    actually escaped. Only the innermost MAXIMUM_SIGNATURE_FRAMES frames of that block are kept.
    """
    if not isinstance(traceback_text, str):
        raise TypeError(f"traceback_text must be str, got {type(traceback_text).__name__}")
    frames: list[tuple[str, str]] = []
    exception_line: str | None = None
    for raw_line in traceback_text.splitlines():
        if raw_line.strip() == _TRACEBACK_HEADER:
            frames = []
            exception_line = None
            continue
        frame_match = _FRAME_PATTERN.match(raw_line)
        if frame_match:
            function_name = frame_match.group("function") or "<module>"
            frames.append((frame_match.group("path"), function_name.strip()))
            exception_line = None
            continue
        is_unindented = bool(raw_line) and not raw_line[0].isspace()
        if is_unindented and exception_line is None and _EXCEPTION_PATTERN.match(raw_line.rstrip()):
            exception_line = raw_line.rstrip()
    if exception_line is None:
        exception_type, example_message = UNPARSED_EXCEPTION_TYPE, ""
    else:
        exception_match = _EXCEPTION_PATTERN.match(exception_line)
        exception_type = scrub_sensitive_text(exception_match.group("type"))[:MAXIMUM_EXCEPTION_TYPE_CHARACTERS]
        example_message = scrub_sensitive_text(exception_match.group("message") or "")
        example_message = example_message[:MAXIMUM_EXAMPLE_MESSAGE_CHARACTERS]
    omitted_outer_frame_count = max(0, len(frames) - MAXIMUM_SIGNATURE_FRAMES)
    kept_frames = frames[omitted_outer_frame_count:]
    normalized = tuple(
        f"{normalize_frame_path(path)} in {scrub_sensitive_text(function)}"[:MAXIMUM_FRAME_TEXT_CHARACTERS]
        for path, function in kept_frames
    )
    return ParsedCrash(
        exception_type=exception_type,
        frames=normalized,
        omitted_outer_frame_count=omitted_outer_frame_count,
        example_message=example_message,
    )


def compute_crash_signature_identifier(parsed_crash: ParsedCrash) -> str:
    """Stable identifier: SHA-256 over canonical JSON of exception type and normalized frames, first 16 hex digits."""
    canonical_payload = json.dumps(
        {"exception_type": parsed_crash.exception_type, "frames": list(parsed_crash.frames)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "crash-" + hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RunRecord:
    """One run in a campaign. `traceback_text` is required for crashes and must be None for every other outcome."""

    run_sequence_number: int
    outcome: str
    traceback_text: str | None = None

    def __post_init__(self) -> None:
        if self.outcome not in RUN_OUTCOMES:
            raise ValueError(f"unknown run outcome {self.outcome!r}; expected one of {RUN_OUTCOMES}")
        if self.run_sequence_number < 0:
            raise ValueError(f"run_sequence_number must be non-negative, got {self.run_sequence_number}")
        if self.outcome == RUN_OUTCOME_CRASH and self.traceback_text is None:
            raise ValueError(f"crash run {self.run_sequence_number} has no traceback_text; use '' if none exists")
        if self.outcome != RUN_OUTCOME_CRASH and self.traceback_text is not None:
            raise ValueError(f"{self.outcome} run {self.run_sequence_number} must not carry a traceback")


@dataclass(frozen=True)
class SignatureSummary:
    signature_identifier: str
    exception_type: str
    frames: tuple[str, ...]
    omitted_outer_frame_count: int
    occurrence_count: int
    first_run_sequence_number: int
    last_run_sequence_number: int
    example_message: str


@dataclass(frozen=True)
class CrashAggregationReport:
    status: str
    requested_window_run_count: int | None
    runs_in_window: int
    attempted_runs: int
    completed_runs: int
    crash_runs: int
    gate_veto_runs: int
    cancelled_runs: int
    crash_rate: float | None
    warning_crash_basis_points: int
    veto_crash_basis_points: int
    signatures: tuple[SignatureSummary, ...]
    top_signatures: tuple[SignatureSummary, ...]


def classify_crash_rate_status(
    crash_runs: int,
    attempted_runs: int,
    warning_crash_basis_points: int = DEFAULT_WARNING_CRASH_BASIS_POINTS,
    veto_crash_basis_points: int = DEFAULT_VETO_CRASH_BASIS_POINTS,
) -> str:
    """Return unknown (no attempted runs), ok, warning, or veto. Veto is checked first and is the stronger status.

    Thresholds are inclusive: a rate equal to the threshold crosses it. Integer arithmetic keeps the boundary exact.
    """
    if crash_runs < 0 or attempted_runs < 0:
        raise ValueError(f"run counts must be non-negative, got crash_runs={crash_runs}, attempted={attempted_runs}")
    if crash_runs > attempted_runs:
        raise ValueError(f"crash_runs {crash_runs} exceeds attempted_runs {attempted_runs}")
    if not 0 <= warning_crash_basis_points <= veto_crash_basis_points <= WHOLE_BASIS_POINTS:
        raise ValueError(
            "thresholds must satisfy 0 <= warning <= veto <= 10000 basis points, got "
            f"warning={warning_crash_basis_points}, veto={veto_crash_basis_points}"
        )
    if attempted_runs == 0:
        return CRASH_STATUS_UNKNOWN
    if crash_runs * WHOLE_BASIS_POINTS >= veto_crash_basis_points * attempted_runs:
        return CRASH_STATUS_VETO
    if crash_runs * WHOLE_BASIS_POINTS >= warning_crash_basis_points * attempted_runs:
        return CRASH_STATUS_WARNING
    return CRASH_STATUS_OK


def _select_window(runs: list[RunRecord], window_run_count: int | None) -> list[RunRecord]:
    sequence_numbers = [run.run_sequence_number for run in runs]
    duplicates = [number for number, count in Counter(sequence_numbers).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate run_sequence_number values: {sorted(duplicates)}")
    ordered = sorted(runs, key=lambda run: run.run_sequence_number)
    if window_run_count is None:
        return ordered
    if window_run_count < 1:
        raise ValueError(f"window_run_count must be at least 1 or None, got {window_run_count}")
    return ordered[-window_run_count:]


def aggregate_crash_signatures(
    runs: Iterable[RunRecord],
    *,
    window_run_count: int | None = None,
    warning_crash_basis_points: int = DEFAULT_WARNING_CRASH_BASIS_POINTS,
    veto_crash_basis_points: int = DEFAULT_VETO_CRASH_BASIS_POINTS,
) -> CrashAggregationReport:
    """Group crashes in the most recent `window_run_count` runs (all runs when None) and classify the crash rate.

    An empty window returns status unknown with crash_rate None. Zero crashes among attempted runs returns a real
    0.0 with status ok. Signatures are sorted by occurrence count (descending), then identifier.
    """
    window = _select_window(list(runs), window_run_count)
    outcome_counts = Counter(run.outcome for run in window)
    crash_runs = outcome_counts[RUN_OUTCOME_CRASH]
    attempted_runs = len(window) - outcome_counts[RUN_OUTCOME_CANCELLED]
    status = classify_crash_rate_status(crash_runs, attempted_runs, warning_crash_basis_points, veto_crash_basis_points)
    crash_rate = None if attempted_runs == 0 else crash_runs / attempted_runs

    grouped: dict[str, list[object]] = {}
    for run in window:
        if run.outcome != RUN_OUTCOME_CRASH:
            continue
        parsed = parse_python_traceback(run.traceback_text or "")
        identifier = compute_crash_signature_identifier(parsed)
        if identifier not in grouped:
            grouped[identifier] = [parsed, 0, run.run_sequence_number, run.run_sequence_number]
        entry = grouped[identifier]
        entry[1] += 1
        entry[3] = run.run_sequence_number

    summaries = [
        SignatureSummary(
            signature_identifier=identifier,
            exception_type=parsed.exception_type,
            frames=parsed.frames,
            omitted_outer_frame_count=parsed.omitted_outer_frame_count,
            occurrence_count=count,
            first_run_sequence_number=first_sequence,
            last_run_sequence_number=last_sequence,
            example_message=parsed.example_message,
        )
        for identifier, (parsed, count, first_sequence, last_sequence) in grouped.items()
    ]
    summaries.sort(key=lambda summary: (-summary.occurrence_count, summary.signature_identifier))
    surfaced = status in (CRASH_STATUS_WARNING, CRASH_STATUS_VETO)
    top_signatures = tuple(summaries[:TOP_SIGNATURES_SURFACED_AT_WARNING]) if surfaced else ()

    return CrashAggregationReport(
        status=status,
        requested_window_run_count=window_run_count,
        runs_in_window=len(window),
        attempted_runs=attempted_runs,
        completed_runs=outcome_counts[RUN_OUTCOME_COMPLETED],
        crash_runs=crash_runs,
        gate_veto_runs=outcome_counts[RUN_OUTCOME_GATE_VETO],
        cancelled_runs=outcome_counts[RUN_OUTCOME_CANCELLED],
        crash_rate=crash_rate,
        warning_crash_basis_points=warning_crash_basis_points,
        veto_crash_basis_points=veto_crash_basis_points,
        signatures=tuple(summaries),
        top_signatures=top_signatures,
    )
