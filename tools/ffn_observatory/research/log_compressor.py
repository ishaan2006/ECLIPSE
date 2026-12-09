"""R108 log compressor: a bounded display view of a run log that keeps errors, status and references.

The compressed result is a view. The original bytes are not modified or deleted; the view records the SHA-256 of the
original and the 1-based line number and UTF-8 byte offset of every line it shows, so the caller can seek back.

What survives compression, in order of priority:
1. Warning and error lines (bounded by a byte budget; omitted counts are explicit).
2. Completion status lines and the last reported exit code (absent exit code is None, never 0).
3. The last lines of the log (tail), with the omitted head count stated.
4. Counts of repeated lines after replacing digits with a placeholder.
File and commit references are extracted from the same lines, so they are preserved as text.

Display policy, applied to every line before it is stored: terminal control sequences are removed, carriage-return
progress overwrites keep only the final segment, secrets and home directory names are scrubbed (shared with R107),
characters outside printable ASCII become "?", and each line is capped at MAXIMUM_DISPLAY_LINE_CHARACTERS.

All counts are [host] measurements of the supplied text. Nothing here reads a device or runs a model.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

from tools.ffn_observatory.research.crash_signatures import scrub_sensitive_text

DEFAULT_MAXIMUM_TAIL_LINES = 40
DEFAULT_MAXIMUM_DISPLAY_BYTES = 16_384
DEFAULT_MAXIMUM_PRESERVED_ERROR_BYTES = 6_144
DEFAULT_MAXIMUM_REPEATED_GROUPS = 10
DEFAULT_MAXIMUM_STATUS_LINES = 20
MAXIMUM_DISPLAY_LINE_CHARACTERS = 240
MAXIMUM_FILE_REFERENCES = 50
MAXIMUM_COMMIT_REFERENCES = 20
MINIMUM_DISPLAY_BYTES = 8_192
HEADER_RESERVED_BYTES = 1_024
STATUS_SECTION_BYTE_BUDGET = 1_024
REPEATED_SECTION_BYTE_BUDGET = 1_024
FILE_REFERENCE_BYTE_BUDGET = 640
COMMIT_REFERENCE_BYTE_BUDGET = 384
MAXIMUM_RAW_LINE_CHARACTERS_BEFORE_SCRUB = 4_096

COMPLETION_EMPTY = "empty"
COMPLETION_EXIT_REPORTED = "exit_reported"
COMPLETION_NOT_REPORTED = "not_reported"

_ANSI_CONTROL_SEQUENCE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_NON_PRINTABLE_ASCII = re.compile(r"[^\x20-\x7e\t]")
_DIGIT_RUN = re.compile(r"\d+")
_WARNING_OR_ERROR_PATTERN = re.compile(
    r"(?i)\b(error|errors|exception|traceback|fatal|critical|panic|failed|failure|warn|warning|warnings)\b"
)
_STATUS_PATTERN = re.compile(
    r"(?i)\b(status|done|complete|completed|finished|exit|exited|returncode|return code|aborted|interrupted|"
    r"cancelled|canceled|timeout|succeeded)\b"
)
_EXIT_CODE_PATTERN = re.compile(r"(?i)\b(?:exit(?:ed)?(?: with)?(?: code| status)?|return ?code)\s*[:=]?\s*(-?\d+)\b")
_FILE_REFERENCE_PATTERN = re.compile(r"[\w./-]+\.(?:py|c|h|md|json|txt|csv|pt|log|yaml|toml|sh|tex)(?::\d+)?")
_COMMIT_CONTEXT_PATTERN = re.compile(r"(?i)\b(commit|sha|revision|head)\b")
_HEX_TOKEN_PATTERN = re.compile(r"\b[0-9a-f]{7,40}\b")


@dataclass(frozen=True)
class LogLineReference:
    """A displayed line. `byte_offset` is where the line starts in the UTF-8 form of the original text."""

    line_number: int
    byte_offset: int
    display_text: str


@dataclass(frozen=True)
class RepeatedLineGroup:
    normalized_key: str
    occurrence_count: int
    first_line_number: int
    last_line_number: int
    example_display_text: str


@dataclass(frozen=True)
class CompressedLogView:
    source_sha256: str
    source_total_bytes: int
    source_total_lines: int
    completion_status: str
    exit_status: int | None
    omitted_head_line_count: int
    tail_lines: tuple[LogLineReference, ...]
    preserved_error_lines: tuple[LogLineReference, ...]
    omitted_preserved_error_line_count: int
    status_lines: tuple[LogLineReference, ...]
    repeated_line_groups: tuple[RepeatedLineGroup, ...]
    file_references: tuple[str, ...]
    commit_references: tuple[str, ...]
    maximum_display_bytes: int

    @property
    def is_empty(self) -> bool:
        return self.source_total_lines == 0

    @property
    def is_tail_truncated(self) -> bool:
        return self.omitted_head_line_count > 0


def make_display_safe_line(raw_line: str) -> str:
    """Apply the display policy to one raw line. The result is printable ASCII, at most the line cap, with no secrets."""
    without_control_sequences = _ANSI_CONTROL_SEQUENCE.sub("", raw_line)
    final_overwrite_segment = without_control_sequences.split("\r")[-1]
    without_other_controls = "".join(
        character if character == "\t" or (character >= " " and character != "\x7f") else ""
        for character in final_overwrite_segment
    ).expandtabs(4)
    raw_hidden_character_count = max(0, len(without_other_controls) - MAXIMUM_RAW_LINE_CHARACTERS_BEFORE_SCRUB)
    scrubbed = scrub_sensitive_text(without_other_controls[:MAXIMUM_RAW_LINE_CHARACTERS_BEFORE_SCRUB])
    printable = _NON_PRINTABLE_ASCII.sub("?", scrubbed)
    if len(printable) > MAXIMUM_DISPLAY_LINE_CHARACTERS:
        raw_hidden_character_count += len(printable) - MAXIMUM_DISPLAY_LINE_CHARACTERS
        printable = printable[:MAXIMUM_DISPLAY_LINE_CHARACTERS]
    if raw_hidden_character_count:
        return printable + f"[+{raw_hidden_character_count} chars hidden]"
    return printable


def _split_lines(text: str) -> list[str]:
    if text == "":
        return []
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return lines


def _format_line_reference(reference: LogLineReference) -> str:
    return f"L{reference.line_number} @byte {reference.byte_offset}: {reference.display_text}"


def _formatted_bytes(reference: LogLineReference) -> int:
    return len(_format_line_reference(reference).encode("utf-8")) + 1


def _select_bounded_from_ends(
    candidates: list[LogLineReference], byte_budget: int
) -> tuple[list[LogLineReference], int]:
    """Keep the first and last candidates that fit half the budget each; return (kept in order, omitted count)."""
    half_budget = byte_budget // 2
    kept_front: list[LogLineReference] = []
    spent = 0
    index = 0
    while index < len(candidates) and spent + _formatted_bytes(candidates[index]) <= half_budget:
        spent += _formatted_bytes(candidates[index])
        kept_front.append(candidates[index])
        index += 1
    kept_back: list[LogLineReference] = []
    spent_back = 0
    back_index = len(candidates) - 1
    while back_index >= index and spent_back + _formatted_bytes(candidates[back_index]) <= byte_budget - spent:
        spent_back += _formatted_bytes(candidates[back_index])
        kept_back.append(candidates[back_index])
        back_index -= 1
    kept_back.reverse()
    omitted = len(candidates) - len(kept_front) - len(kept_back)
    return kept_front + kept_back, omitted


def _select_last_within_budget(
    candidates: list[LogLineReference], byte_budget: int, maximum_lines: int
) -> tuple[LogLineReference, ...]:
    chosen: list[LogLineReference] = []
    spent = 0
    for reference in reversed(candidates):
        if len(chosen) >= maximum_lines or spent + _formatted_bytes(reference) > byte_budget:
            break
        chosen.append(reference)
        spent += _formatted_bytes(reference)
    chosen.reverse()
    return tuple(chosen)


def _bounded_joined_values(values: list[str], byte_budget: int, maximum_count: int) -> tuple[str, ...]:
    """Unique values in first-seen order, kept while their ", "-joined text fits the byte budget."""
    unique = list(dict.fromkeys(values))[:maximum_count]
    chosen: list[str] = []
    for value in unique:
        candidate_text = ", ".join(chosen + [value])
        if len(candidate_text.encode("utf-8")) > byte_budget:
            break
        chosen.append(value)
    return tuple(chosen)


def compress_log_text(
    source: str | bytes,
    *,
    maximum_tail_lines: int = DEFAULT_MAXIMUM_TAIL_LINES,
    maximum_display_bytes: int = DEFAULT_MAXIMUM_DISPLAY_BYTES,
    maximum_preserved_error_bytes: int = DEFAULT_MAXIMUM_PRESERVED_ERROR_BYTES,
    maximum_repeated_groups: int = DEFAULT_MAXIMUM_REPEATED_GROUPS,
) -> CompressedLogView:
    """Build the bounded view of one log. Empty input returns completion "empty" and exit_status None, not an error.

    Raises ValueError for non-positive bounds, bounds too small to hold the fixed sections, or unsupported types.
    """
    if isinstance(source, bytes):
        source_bytes = source
        text = source.decode("utf-8", errors="replace")
    elif isinstance(source, str):
        text = source
        source_bytes = source.encode("utf-8")
    else:
        raise TypeError(f"log source must be str or bytes, got {type(source).__name__}")
    for name, value in (
        ("maximum_tail_lines", maximum_tail_lines),
        ("maximum_repeated_groups", maximum_repeated_groups),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if maximum_display_bytes < MINIMUM_DISPLAY_BYTES:
        raise ValueError(f"maximum_display_bytes must be at least {MINIMUM_DISPLAY_BYTES}, got {maximum_display_bytes}")
    if maximum_preserved_error_bytes < 1:
        raise ValueError(f"maximum_preserved_error_bytes must be at least 1, got {maximum_preserved_error_bytes}")
    error_byte_budget = min(maximum_preserved_error_bytes, maximum_display_bytes // 3)
    status_byte_budget = min(STATUS_SECTION_BYTE_BUDGET, maximum_display_bytes // 8)
    repeated_byte_budget = min(REPEATED_SECTION_BYTE_BUDGET, maximum_display_bytes // 8)

    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    raw_lines = _split_lines(text)
    references: list[LogLineReference] = []
    byte_offset = 0
    for line_index, raw_line in enumerate(raw_lines):
        references.append(
            LogLineReference(
                line_number=line_index + 1,
                byte_offset=byte_offset,
                display_text=make_display_safe_line(raw_line),
            )
        )
        byte_offset += len(raw_line.encode("utf-8")) + 1

    if not references:
        return CompressedLogView(
            source_sha256=source_sha256,
            source_total_bytes=len(source_bytes),
            source_total_lines=0,
            completion_status=COMPLETION_EMPTY,
            exit_status=None,
            omitted_head_line_count=0,
            tail_lines=(),
            preserved_error_lines=(),
            omitted_preserved_error_line_count=0,
            status_lines=(),
            repeated_line_groups=(),
            file_references=(),
            commit_references=(),
            maximum_display_bytes=maximum_display_bytes,
        )

    error_candidates = [ref for ref in references if _WARNING_OR_ERROR_PATTERN.search(ref.display_text)]
    preserved_errors, omitted_errors = _select_bounded_from_ends(error_candidates, error_byte_budget)

    status_candidates = [ref for ref in references if _STATUS_PATTERN.search(ref.display_text)]
    status_lines = _select_last_within_budget(status_candidates, status_byte_budget, DEFAULT_MAXIMUM_STATUS_LINES)

    exit_status: int | None = None
    for reference in references:
        exit_match = _EXIT_CODE_PATTERN.search(reference.display_text)
        if exit_match:
            exit_status = int(exit_match.group(1))
    completion_status = COMPLETION_EXIT_REPORTED if exit_status is not None else COMPLETION_NOT_REPORTED

    normalized_counter: Counter[str] = Counter()
    first_seen: dict[str, LogLineReference] = {}
    last_line_number: dict[str, int] = {}
    for reference in references:
        key = _DIGIT_RUN.sub("<n>", reference.display_text)
        normalized_counter[key] += 1
        first_seen.setdefault(key, reference)
        last_line_number[key] = reference.line_number
    repeated_candidates = [
        RepeatedLineGroup(
            normalized_key=key,
            occurrence_count=count,
            first_line_number=first_seen[key].line_number,
            last_line_number=last_line_number[key],
            example_display_text=first_seen[key].display_text,
        )
        for key, count in normalized_counter.items()
        if count >= 2
    ]
    repeated_candidates.sort(key=lambda group: (-group.occurrence_count, group.first_line_number))
    repeated_groups = _bounded_repeated_groups(repeated_candidates, repeated_byte_budget, maximum_repeated_groups)

    file_references = _bounded_joined_values(
        [match.group(0) for ref in references for match in _FILE_REFERENCE_PATTERN.finditer(ref.display_text)],
        FILE_REFERENCE_BYTE_BUDGET,
        MAXIMUM_FILE_REFERENCES,
    )
    commit_references = _bounded_joined_values(
        [
            match.group(0)
            for ref in references
            if _COMMIT_CONTEXT_PATTERN.search(ref.display_text)
            for match in _HEX_TOKEN_PATTERN.finditer(ref.display_text)
            if any(character.isdigit() for character in match.group(0))
        ],
        COMMIT_REFERENCE_BYTE_BUDGET,
        MAXIMUM_COMMIT_REFERENCES,
    )

    fixed_section_bytes = HEADER_RESERVED_BYTES
    fixed_section_bytes += sum(_formatted_bytes(ref) for ref in preserved_errors)
    fixed_section_bytes += sum(_formatted_bytes(ref) for ref in status_lines)
    fixed_section_bytes += sum(len(_format_repeated_group(group).encode("utf-8")) + 1 for group in repeated_groups)
    fixed_section_bytes += len(", ".join(file_references).encode("utf-8"))
    fixed_section_bytes += len(", ".join(commit_references).encode("utf-8"))
    tail_budget = maximum_display_bytes - fixed_section_bytes
    tail_lines = _select_last_within_budget(references, max(tail_budget, 0), maximum_tail_lines)
    omitted_head = len(references) - len(tail_lines)

    return CompressedLogView(
        source_sha256=source_sha256,
        source_total_bytes=len(source_bytes),
        source_total_lines=len(references),
        completion_status=completion_status,
        exit_status=exit_status,
        omitted_head_line_count=omitted_head,
        tail_lines=tail_lines,
        preserved_error_lines=tuple(preserved_errors),
        omitted_preserved_error_line_count=omitted_errors,
        status_lines=status_lines,
        repeated_line_groups=repeated_groups,
        file_references=file_references,
        commit_references=commit_references,
        maximum_display_bytes=maximum_display_bytes,
    )


def _bounded_repeated_groups(
    candidates: list[RepeatedLineGroup], byte_budget: int, maximum_count: int
) -> tuple[RepeatedLineGroup, ...]:
    chosen: list[RepeatedLineGroup] = []
    spent = 0
    for group in candidates:
        if len(chosen) >= maximum_count:
            break
        cost = len(_format_repeated_group(group).encode("utf-8")) + 1
        if spent + cost > byte_budget:
            break
        chosen.append(group)
        spent += cost
    return tuple(chosen)


def _format_repeated_group(group: RepeatedLineGroup) -> str:
    return (
        f"x{group.occurrence_count} (lines {group.first_line_number}..{group.last_line_number}): "
        f"{group.example_display_text}"
    )


def render_display_text(view: CompressedLogView) -> str:
    """Render the bounded view as text. Its UTF-8 length never exceeds view.maximum_display_bytes.

    Truncation is stated in the first line of the output, never silently implied.
    """
    header = (
        f"[LOG VIEW] sha256={view.source_sha256} total_lines={view.source_total_lines} "
        f"total_bytes={view.source_total_bytes} completion={view.completion_status} exit_status={view.exit_status}"
    )
    sections = [header]
    if view.is_empty:
        sections.append("[EMPTY] the log has no lines; this is an explicit empty result, not a crash")
    if view.is_tail_truncated:
        sections.append(
            f"[TRUNCATED] {view.omitted_head_line_count} earlier lines are not shown; the original log is retained"
        )
    if view.preserved_error_lines or view.omitted_preserved_error_line_count:
        sections.append(
            f"== warnings and errors ({len(view.preserved_error_lines)} shown, "
            f"{view.omitted_preserved_error_line_count} omitted) =="
        )
        sections.extend(_format_line_reference(ref) for ref in view.preserved_error_lines)
    if view.status_lines:
        sections.append("== status ==")
        sections.extend(_format_line_reference(ref) for ref in view.status_lines)
    if view.repeated_line_groups:
        sections.append("== repeated lines ==")
        sections.extend(_format_repeated_group(group) for group in view.repeated_line_groups)
    if view.file_references:
        sections.append("== file references ==")
        sections.append(", ".join(view.file_references))
    if view.commit_references:
        sections.append("== commit references ==")
        sections.append(", ".join(view.commit_references))
    if view.tail_lines:
        sections.append(f"== tail (last {len(view.tail_lines)} of {view.source_total_lines} lines) ==")
        sections.extend(_format_line_reference(ref) for ref in view.tail_lines)
    rendered = "\n".join(sections)
    if len(rendered.encode("utf-8")) > view.maximum_display_bytes:
        raise RuntimeError(
            "internal: rendered log view exceeds its byte budget; "
            f"{len(rendered.encode('utf-8'))} > {view.maximum_display_bytes}"
        )
    return rendered
