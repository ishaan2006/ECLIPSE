"""R107 crash signature aggregation and R108 log compression: adversarial fixtures with hand-computed expectations.

Expected values below are derived by hand from the fixture text, not read back from the implementation. Rates are
checked with integer arithmetic first. Every test that uses a secret uses an obviously fake value.
"""

from __future__ import annotations

import hashlib
import random

import pytest

from tools.ffn_observatory.research.crash_signatures import (
    CRASH_STATUS_OK,
    CRASH_STATUS_UNKNOWN,
    CRASH_STATUS_VETO,
    CRASH_STATUS_WARNING,
    MAXIMUM_SIGNATURE_FRAMES,
    RUN_OUTCOME_CANCELLED,
    RUN_OUTCOME_COMPLETED,
    RUN_OUTCOME_CRASH,
    RUN_OUTCOME_GATE_VETO,
    UNPARSED_EXCEPTION_TYPE,
    RunRecord,
    aggregate_crash_signatures,
    classify_crash_rate_status,
    compute_crash_signature_identifier,
    parse_python_traceback,
    scrub_sensitive_text,
)
from tools.ffn_observatory.research.evaluator_fuzzer import candidate_crash_traceback_text
from tools.ffn_observatory.research.log_compressor import (
    COMPLETION_EMPTY,
    COMPLETION_EXIT_REPORTED,
    COMPLETION_NOT_REPORTED,
    compress_log_text,
    make_display_safe_line,
    render_display_text,
)


def _traceback(frames: list[tuple[str, int, str]], exception_line: str) -> str:
    lines = ["Traceback (most recent call last):"]
    for path, line_number, function_name in frames:
        lines.append(f'  File "{path}", line {line_number}, in {function_name}')
        lines.append("    some_code()")
    lines.append(exception_line)
    return "\n".join(lines) + "\n"


CRASH_FRAMES = [
    ("/Users/alice/work/ffx/tools/runner.py", 10, "main"),
    ("/Users/alice/work/ffx/tools/runner.py", 42, "run_candidate"),
    ("/Users/alice/work/ffx/tools/evaluator.py", 7, "evaluate"),
]


def _crash(sequence: int, traceback_text: str) -> RunRecord:
    return RunRecord(run_sequence_number=sequence, outcome=RUN_OUTCOME_CRASH, traceback_text=traceback_text)


def _completed(sequence: int) -> RunRecord:
    return RunRecord(run_sequence_number=sequence, outcome=RUN_OUTCOME_COMPLETED)


# ---------------------------------------------------------------------------
# R107: signature identity
# ---------------------------------------------------------------------------


def test_same_crash_at_other_addresses_lines_and_home_user_shares_one_signature() -> None:
    first = _traceback(CRASH_FRAMES, "ValueError: bad object at 0x7f3a2b1c4d50")
    moved = [
        ("/Users/bob/elsewhere/ffx/tools/runner.py", 99, "main"),
        ("/Users/bob/elsewhere/ffx/tools/runner.py", 3, "run_candidate"),
        ("/Users/bob/elsewhere/ffx/tools/evaluator.py", 1000, "evaluate"),
    ]
    second = _traceback(moved, "ValueError: bad object at 0x7f9b0011aa22")

    assert compute_crash_signature_identifier(parse_python_traceback(first)) == (
        compute_crash_signature_identifier(parse_python_traceback(second))
    )
    report = aggregate_crash_signatures([_crash(0, first), _crash(1, second)])
    assert len(report.signatures) == 1
    assert report.signatures[0].occurrence_count == 2
    assert report.signatures[0].first_run_sequence_number == 0
    assert report.signatures[0].last_run_sequence_number == 1


def test_changed_innermost_function_or_exception_type_gives_a_different_signature() -> None:
    base = _traceback(CRASH_FRAMES, "ValueError: x")
    other_function = _traceback(CRASH_FRAMES[:2] + [(CRASH_FRAMES[2][0], 7, "evaluate_other")], "ValueError: x")
    other_type = _traceback(CRASH_FRAMES, "KeyError: x")
    identifiers = {
        compute_crash_signature_identifier(parse_python_traceback(text)) for text in (base, other_function, other_type)
    }
    assert len(identifiers) == 3
    assert all(identifier.startswith("crash-") and len(identifier) == len("crash-") + 16 for identifier in identifiers)


def test_message_text_alone_does_not_split_a_signature_but_is_kept_scrubbed_for_display() -> None:
    first = parse_python_traceback(_traceback(CRASH_FRAMES, "RuntimeError: token=abc123SECRETVALUE failed"))
    second = parse_python_traceback(_traceback(CRASH_FRAMES, "RuntimeError: a different message"))
    assert compute_crash_signature_identifier(first) == compute_crash_signature_identifier(second)
    assert "abc123SECRETVALUE" not in first.example_message
    assert "token=<redacted>" in first.example_message


def test_secrets_and_credentials_never_appear_in_report_text() -> None:
    fake_key = "sk-FAKEKEYFORTESTSONLY9999"
    fake_bearer = "BearerFAKEtokenABC123"
    fake_url_password = "hunter2FAKEpassword"
    fake_hf = "hf_FAKEHFTOKENFORTESTS1234"
    message = (
        f"auth failed api_key={fake_key} header=Authorization: {fake_bearer} "
        f"url=https://user:{fake_url_password}@example.invalid/x hf={fake_hf}"
    )
    traceback_text = _traceback(CRASH_FRAMES, f"PermissionError: {message}")
    report = aggregate_crash_signatures([_crash(0, traceback_text), _crash(1, traceback_text)])
    rendered_report = repr(report)
    for secret in (fake_key, fake_bearer, fake_url_password, fake_hf, "alice"):
        assert secret not in rendered_report
    assert "<redacted>" in report.signatures[0].example_message


@pytest.mark.parametrize(
    ("raw_text", "expected_text"),
    [
        ("0x7f3a2b1c4d50", "<address>"),
        ("password: hunter2", "password: <redacted>"),
        ("token count 5", "token count 5"),
        ("/home/carol/project/x.py", "/home/<user>/project/x.py"),
        ("C:\\Users\\dave\\x.py", "C:\\Users\\<user>\\x.py"),
        ("ghp_FAKEGITHUBTOKEN1234567", "<redacted-token>"),
        ("AKIAABCDEFGHIJKLMNOP", "<redacted-token>"),
    ],
)
def test_scrubber_replaces_each_sensitive_shape_and_leaves_ordinary_words(raw_text: str, expected_text: str) -> None:
    assert scrub_sensitive_text(raw_text) == expected_text


def test_frame_cap_keeps_innermost_frames_and_states_how_many_were_dropped() -> None:
    frames = [(f"/Users/erin/proj/mod{index}.py", index, f"level_{index}") for index in range(12)]
    parsed = parse_python_traceback(_traceback(frames, "OSError: disk"))
    assert len(parsed.frames) == MAXIMUM_SIGNATURE_FRAMES == 8
    assert parsed.omitted_outer_frame_count == 4
    # "/Users/erin/proj/modN.py" scrubs to "/Users/<user>/proj/modN.py"; the last three components keep <user>.
    assert parsed.frames[0] == "<user>/proj/mod4.py in level_4"
    assert parsed.frames[-1] == "<user>/proj/mod11.py in level_11"


def test_difference_only_in_dropped_outer_frames_collapses_but_inner_difference_separates() -> None:
    inner = [(f"/Users/erin/proj/outer{index}.py", 1, f"outer_{index}") for index in range(4)]
    shared_inner = [(f"/x/proj/inner{index}.py", 1, f"inner_{index}") for index in range(8)]
    with_outer_a = _traceback(inner + shared_inner, "OSError: disk")
    with_outer_b = _traceback([("/y/other/top.py", 1, "top")] + inner[:3] + shared_inner, "OSError: disk")
    changed_inner = _traceback(inner + shared_inner[:-1] + [("/x/proj/inner7.py", 1, "inner_changed")], "OSError: disk")
    id_a = compute_crash_signature_identifier(parse_python_traceback(with_outer_a))
    id_b = compute_crash_signature_identifier(parse_python_traceback(with_outer_b))
    id_changed = compute_crash_signature_identifier(parse_python_traceback(changed_inner))
    assert id_a == id_b
    assert id_a != id_changed


def test_empty_or_frameless_traceback_is_explicitly_unparsed_not_a_crash_of_unknown_kind() -> None:
    empty = parse_python_traceback("")
    assert empty.exception_type == UNPARSED_EXCEPTION_TYPE
    assert empty.frames == ()
    frameless = parse_python_traceback("ZeroDivisionError: division by zero\n")
    assert frameless.exception_type == "ZeroDivisionError"
    assert frameless.frames == ()


def test_chained_traceback_uses_only_the_final_escaping_block() -> None:
    first_block = _traceback([("/a/b/first.py", 1, "first")], "KeyError: 'inner'")
    final_block = _traceback([("/a/b/second.py", 2, "second")], "RuntimeError: outer")
    chained = first_block + "\nDuring handling of the above exception, another exception occurred:\n\n" + final_block
    parsed = parse_python_traceback(chained)
    assert parsed.exception_type == "RuntimeError"
    assert parsed.frames == ("a/b/second.py in second",)


# ---------------------------------------------------------------------------
# R107: crash rate, status and window
# ---------------------------------------------------------------------------


def test_no_runs_gives_unknown_status_and_null_rate_not_zero() -> None:
    report = aggregate_crash_signatures([])
    assert report.status == CRASH_STATUS_UNKNOWN
    assert report.crash_rate is None
    assert report.attempted_runs == 0
    assert report.signatures == () and report.top_signatures == ()


def test_only_cancelled_runs_is_unknown_not_zero_percent() -> None:
    runs = [RunRecord(run_sequence_number=index, outcome=RUN_OUTCOME_CANCELLED) for index in range(4)]
    report = aggregate_crash_signatures(runs)
    assert report.status == CRASH_STATUS_UNKNOWN
    assert report.crash_rate is None
    assert report.cancelled_runs == 4


def test_completed_runs_without_crashes_report_a_real_zero_rate() -> None:
    report = aggregate_crash_signatures([_completed(index) for index in range(5)])
    assert report.status == CRASH_STATUS_OK
    assert report.crash_rate == 0.0
    assert report.attempted_runs == 5
    assert report.top_signatures == ()


@pytest.mark.parametrize(
    ("crash_runs", "attempted_runs", "expected_status"),
    [
        (2, 20, CRASH_STATUS_OK),  # 10%, below the 15% warning line
        (3, 20, CRASH_STATUS_WARNING),  # exactly 15%: the threshold is inclusive
        (1, 7, CRASH_STATUS_OK),  # 14.28%
        (2, 13, CRASH_STATUS_WARNING),  # 15.38%
        (5, 20, CRASH_STATUS_WARNING),  # 25%, below the 30% veto line
        (6, 20, CRASH_STATUS_VETO),  # exactly 30%: veto is inclusive
        (20, 20, CRASH_STATUS_VETO),
    ],
)
def test_threshold_boundaries_use_exact_integer_comparison(
    crash_runs: int, attempted_runs: int, expected_status: str
) -> None:
    assert classify_crash_rate_status(crash_runs, attempted_runs) == expected_status


def test_gate_vetoes_are_not_crashes_and_cancellations_leave_the_denominator() -> None:
    runs = (
        [_crash(index, _traceback(CRASH_FRAMES, "ValueError: x")) for index in range(3)]
        + [RunRecord(run_sequence_number=3 + index, outcome=RUN_OUTCOME_GATE_VETO) for index in range(3)]
        + [RunRecord(run_sequence_number=6 + index, outcome=RUN_OUTCOME_CANCELLED) for index in range(5)]
        + [_completed(11 + index) for index in range(10)]
    )
    report = aggregate_crash_signatures(runs)
    # Hand computed: attempted = 3 crash + 3 veto + 10 completed = 16; 3 / 16 = 18.75% >= 15% -> warning.
    assert report.attempted_runs == 16
    assert report.crash_runs == 3
    assert report.gate_veto_runs == 3
    assert report.cancelled_runs == 5
    assert report.crash_rate == pytest.approx(3 / 16)
    assert report.status == CRASH_STATUS_WARNING


def test_vetoed_runs_alone_never_raise_the_crash_status() -> None:
    runs = [RunRecord(run_sequence_number=index, outcome=RUN_OUTCOME_GATE_VETO) for index in range(10)]
    report = aggregate_crash_signatures(runs)
    assert report.crash_rate == 0.0
    assert report.status == CRASH_STATUS_OK
    assert report.signatures == ()


def test_warning_surfaces_top_three_signatures_with_counts_and_ok_surfaces_none() -> None:
    traces = {
        "a": _traceback([("/p/q/a.py", 1, "fa")], "ValueError: x"),
        "b": _traceback([("/p/q/b.py", 1, "fb")], "KeyError: y"),
        "c": _traceback([("/p/q/c.py", 1, "fc")], "IndexError: z"),
        "d": _traceback([("/p/q/d.py", 1, "fd")], "OSError: w"),
    }
    counts = {"a": 4, "b": 3, "c": 2, "d": 1}
    runs: list[RunRecord] = []
    sequence = 0
    for key, count in counts.items():
        for _ in range(count):
            runs.append(_crash(sequence, traces[key]))
            sequence += 1
    runs += [_completed(sequence + index) for index in range(20)]  # 10 crashes of 30 = 33.3%
    # 33.3% is above the 15% warning line and below the 50% veto line passed here, so the status is warning.
    warning_report = aggregate_crash_signatures(runs, veto_crash_basis_points=5000)
    assert warning_report.status == CRASH_STATUS_WARNING
    assert [summary.occurrence_count for summary in warning_report.signatures] == [4, 3, 2, 1]
    assert [summary.occurrence_count for summary in warning_report.top_signatures] == [4, 3, 2]

    quiet_runs = [_crash(0, traces["a"])] + [_completed(index) for index in range(1, 20)]
    quiet_report = aggregate_crash_signatures(quiet_runs)
    assert quiet_report.status == CRASH_STATUS_OK
    assert len(quiet_report.signatures) == 1
    assert quiet_report.top_signatures == ()


def test_window_selects_the_most_recent_runs_by_sequence_not_by_input_order() -> None:
    old_crash = _traceback(CRASH_FRAMES, "ValueError: old")
    runs = [_crash(index, old_crash) for index in range(10)] + [_completed(10 + index) for index in range(20)]
    random.Random(7).shuffle(runs)
    windowed = aggregate_crash_signatures(runs, window_run_count=20)
    assert windowed.runs_in_window == 20
    assert windowed.crash_runs == 0
    assert windowed.crash_rate == 0.0
    whole = aggregate_crash_signatures(runs)
    assert whole.crash_runs == 10
    assert whole.runs_in_window == 30


@pytest.mark.parametrize(
    ("make_bad_input", "message_fragment"),
    [
        (lambda: [_completed(1), _completed(1)], "duplicate run_sequence_number"),
        (lambda: [RunRecord(run_sequence_number=0, outcome=RUN_OUTCOME_CRASH)], "has no traceback_text"),
        (
            lambda: [RunRecord(run_sequence_number=0, outcome=RUN_OUTCOME_COMPLETED, traceback_text="x")],
            "must not carry a traceback",
        ),
        (lambda: [RunRecord(run_sequence_number=0, outcome="exploded")], "unknown run outcome"),
        (lambda: [RunRecord(run_sequence_number=-1, outcome=RUN_OUTCOME_COMPLETED)], "non-negative"),
        (lambda: aggregate_crash_signatures([_completed(0)], window_run_count=0), "window_run_count"),
        (
            lambda: aggregate_crash_signatures(
                [_completed(0)], warning_crash_basis_points=3000, veto_crash_basis_points=1500
            ),
            "thresholds must satisfy",
        ),
    ],
)
def test_invalid_inputs_fail_fast_with_the_offending_value(make_bad_input, message_fragment: str) -> None:
    with pytest.raises(ValueError, match=message_fragment):
        result = make_bad_input()
        if isinstance(result, list):
            aggregate_crash_signatures(result)


def test_fuzzer_hook_crashes_deduplicate_and_calc_errors_are_not_crashes() -> None:
    class CalcRangeError(Exception):
        pass

    def candidate_with_bug(expression: str) -> int:
        if expression == "range":
            raise CalcRangeError("out of range")
        raise RuntimeError(f"bug on {expression}")

    traces = [candidate_crash_traceback_text(candidate_with_bug, expression) for expression in ("1+2", "3*4")]
    assert traces[0] is not None and traces[1] is not None
    assert candidate_crash_traceback_text(candidate_with_bug, "range") is None
    report = aggregate_crash_signatures([_crash(index, text) for index, text in enumerate(traces)])
    assert len(report.signatures) == 1
    assert report.signatures[0].exception_type == "RuntimeError"
    assert report.signatures[0].occurrence_count == 2


# ---------------------------------------------------------------------------
# R108: log compression
# ---------------------------------------------------------------------------


def test_empty_log_is_an_explicit_empty_view_with_null_exit_status() -> None:
    for empty_source in ("", b""):
        view = compress_log_text(empty_source)
        assert view.is_empty
        assert view.completion_status == COMPLETION_EMPTY
        assert view.exit_status is None
        assert view.tail_lines == () and view.preserved_error_lines == ()
        assert view.source_total_lines == 0
        assert view.source_sha256 == hashlib.sha256(b"").hexdigest()
        assert "[EMPTY]" in render_display_text(view)


def test_exit_status_zero_is_reported_as_zero_while_absent_status_stays_null() -> None:
    reported = compress_log_text("step 1 ok\nstep 2 ok\nexit status: 0\n")
    assert reported.exit_status == 0
    assert reported.completion_status == COMPLETION_EXIT_REPORTED
    silent = compress_log_text("step 1 ok\nstep 2 ok\n")
    assert silent.exit_status is None
    assert silent.completion_status == COMPLETION_NOT_REPORTED


def test_huge_log_is_truncated_with_explicit_marker_and_keeps_exact_tail() -> None:
    line_count = 50_000
    text = "".join(f"line {index}\n" for index in range(1, line_count + 1))
    view = compress_log_text(text)
    assert view.source_total_lines == line_count
    assert view.is_tail_truncated
    assert view.source_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert len(view.tail_lines) == 40
    assert view.omitted_head_line_count == line_count - 40
    assert [reference.line_number for reference in view.tail_lines] == list(range(line_count - 39, line_count + 1))
    assert view.tail_lines[-1].display_text == f"line {line_count}"
    rendered = render_display_text(view)
    assert "[TRUNCATED]" in rendered
    assert len(rendered.encode("utf-8")) <= view.maximum_display_bytes


def test_errors_buried_in_the_middle_survive_with_exact_line_numbers_and_byte_offsets() -> None:
    lines = [f"info event {index}" for index in range(1, 50_001)]
    lines[9_999] = "ERROR: device table mismatch"  # line 10000
    lines[24_999] = "WARNING: slow kernel"  # line 25000
    text = "\n".join(lines) + "\n"
    view = compress_log_text(text)
    preserved = {reference.line_number: reference for reference in view.preserved_error_lines}
    assert set(preserved) == {10_000, 25_000}
    expected_offset_of_line_10000 = sum(len(line) + 1 for line in lines[:9_999])
    assert preserved[10_000].byte_offset == expected_offset_of_line_10000
    assert preserved[10_000].display_text == "ERROR: device table mismatch"
    assert view.omitted_preserved_error_line_count == 0


def test_error_flood_is_bounded_keeps_both_ends_and_states_the_omitted_count() -> None:
    total_errors = 5_000
    text = "".join(f"ERROR code {index}\n" for index in range(1, total_errors + 1))
    view = compress_log_text(text)
    kept_numbers = [reference.line_number for reference in view.preserved_error_lines]
    assert kept_numbers[0] == 1
    assert kept_numbers[-1] == total_errors
    assert view.omitted_preserved_error_line_count == total_errors - len(kept_numbers)
    assert view.omitted_preserved_error_line_count > 0
    rendered = render_display_text(view)
    assert f"{view.omitted_preserved_error_line_count} omitted" in rendered
    assert len(rendered.encode("utf-8")) <= view.maximum_display_bytes


def test_display_policy_removes_control_sequences_scrubs_paths_and_keeps_final_progress_segment() -> None:
    text = (
        "\x1b[31mERROR\x1b[0m failed at /Users/alice/proj/run.py\n"
        "progress 10%\r100% done\n"
        "api_key=sk-FAKEKEYFORDISPLAY0001 leaked here\n"
    )
    view = compress_log_text(text)
    rendered = render_display_text(view)
    for forbidden in ("\x1b", "alice", "FAKEKEYFORDISPLAY", "10%"):
        assert forbidden not in rendered
    assert "ERROR failed at /Users/<user>/proj/run.py" in rendered
    assert "100% done" in rendered
    assert "api_key=<redacted>" in rendered


def test_long_line_is_capped_with_an_exact_hidden_count_and_non_ascii_is_replaced() -> None:
    assert make_display_safe_line("a" * 500) == "a" * 240 + "[+260 chars hidden]"
    assert make_display_safe_line("caf\u00e9") == "caf?"


def test_file_and_commit_references_survive_and_hex_words_without_digits_are_not_commits() -> None:
    text = (
        "wrote tools/ffn_observatory/research/x.py:12 for review\n"
        "commit 9f3c2ab1 recorded the change\n"
        "commit abcdefa is a word-like token with no digit\n"
    )
    view = compress_log_text(text)
    assert "tools/ffn_observatory/research/x.py:12" in view.file_references
    assert view.commit_references == ("9f3c2ab1",)


def test_repeated_lines_are_grouped_after_digit_normalization_with_exact_counts() -> None:
    text = "start\nstep 1 ok\nnoise\nstep 2 ok\nstep 3 ok\n"
    view = compress_log_text(text)
    assert len(view.repeated_line_groups) == 1
    group = view.repeated_line_groups[0]
    assert group.normalized_key == "step <n> ok"
    assert group.occurrence_count == 3
    assert (group.first_line_number, group.last_line_number) == (2, 5)


def test_invalid_bytes_are_replaced_while_the_hash_covers_the_original_bytes() -> None:
    raw = b"fine line\nbroken \xff byte\n"
    view = compress_log_text(raw)
    assert view.source_sha256 == hashlib.sha256(raw).hexdigest()
    assert view.source_total_bytes == len(raw)
    assert "broken ? byte" in render_display_text(view)


@pytest.mark.parametrize(
    ("kwargs", "message_fragment"),
    [
        ({"maximum_tail_lines": 0}, "maximum_tail_lines"),
        ({"maximum_display_bytes": 100}, "maximum_display_bytes"),
        ({"maximum_preserved_error_bytes": 0}, "maximum_preserved_error_bytes"),
    ],
)
def test_log_compressor_rejects_unusable_bounds(kwargs: dict[str, int], message_fragment: str) -> None:
    with pytest.raises(ValueError, match=message_fragment):
        compress_log_text("x\n", **kwargs)


def test_non_text_log_source_is_rejected() -> None:
    with pytest.raises(TypeError, match="str or bytes"):
        compress_log_text(12345)  # type: ignore[arg-type]


@pytest.mark.parametrize("budget", [8_192, 16_384, 65_536])
def test_rendered_view_never_exceeds_its_byte_budget_even_with_errors_and_references(budget: int) -> None:
    lines = []
    for index in range(20_000):
        if index % 997 == 0:
            lines.append(f"ERROR at tools/ffn_observatory/research/mod{index}.py:{index} commit 9f3c2ab1{index % 10}")
        else:
            lines.append(f"progress step {index} status ok")
    view = compress_log_text("\n".join(lines) + "\n", maximum_display_bytes=budget)
    rendered = render_display_text(view)
    assert len(rendered.encode("utf-8")) <= budget
    assert view.is_tail_truncated
