"""Backend tests for the FFN Observatory GUI: job runner, sandbox, request security, and the HTTP API.

Every job runs tests/ffn_gui_backend_fixture_runner.py through a fake repository root (tests/ and tools/ symlinked in),
so no test writes into the real build/ folder or depends on other GUI lanes' actions.
"""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

import tools.ffn_observatory.server.app as observatory_app
from tools.ffn_observatory.gui.fs_sandbox import RepositorySandbox, read_extra_allowed_roots_from_config
from tools.ffn_observatory.gui.jobs import JobManager, _JobEventLog
from tools.ffn_observatory.gui.registry import (
    ActionDefinition,
    NavigationCategory,
    ParameterDefinition,
    ParameterKind,
    ResultParser,
    ResultRenderer,
    ResultSpec,
    RuntimeClass,
    SideEffectClass,
    validate_action_definition,
)
from tools.ffn_observatory.gui.security import (
    GuiRequestRejected,
    is_allowed_host_header,
    is_allowed_origin_header,
    parse_json_object_body,
    read_bounded_json_request_body,
    session_token_matches,
)
from tools.ffn_observatory.server import create_server

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNNER_MODULE = "tests.ffn_gui_backend_fixture_runner"
TEST_SESSION_TOKEN = "f" * 64
LONG_SLEEP_CONFIRMATION = "This test job sleeps for up to 120 seconds and writes nothing to the repository."


def _parameter(name: str, kind: ParameterKind, **kwargs: Any) -> ParameterDefinition:
    return ParameterDefinition(name=name, label=name.replace("_", " ").title(), kind=kind, **kwargs)


def _fixture_action(
    action_id: str,
    mode: str,
    *,
    parameters: tuple[ParameterDefinition, ...] = (),
    result: ResultSpec | None = None,
    side_effect_class: SideEffectClass = SideEffectClass.READ_ONLY,
    runtime_class: RuntimeClass = RuntimeClass.SECONDS,
    exclusive_resource: str | None = None,
    confirmation_text: str | None = None,
) -> ActionDefinition:
    return ActionDefinition(
        action_id=action_id,
        title=f"Fixture {action_id}",
        category=NavigationCategory.RUNS,
        group="Fixtures",
        description="Test-only fixture action.",
        base_argv=("-m", RUNNER_MODULE, mode),
        parameters=parameters,
        side_effect_class=side_effect_class,
        runtime_class=runtime_class,
        result=result or ResultSpec(),
        satisfies_capability_ids=("library:tests-fixture",),
        exclusive_resource=exclusive_resource,
        confirmation_text=confirmation_text,
    )


SECONDS_PARAMETER = _parameter("seconds", ParameterKind.NUMBER, cli_flag="--seconds", default=30, minimum=0, maximum=120)
OUTPUT_PARAMETER = _parameter(
    "output",
    ParameterKind.NEW_OUTPUT_PATH_IN_BUILD,
    cli_flag="--output",
    required=True,
    allowed_extensions=(".json", ".csv"),
)
FIXTURE_ACTIONS: tuple[ActionDefinition, ...] = (
    _fixture_action(
        "test.print_lines",
        "print-lines",
        parameters=(
            _parameter("count", ParameterKind.INTEGER, cli_flag="--count", default=3, minimum=0, maximum=100),
            _parameter("stream", ParameterKind.ENUM, cli_flag="--stream", choices=("stdout", "stderr"), default="stdout"),
        ),
    ),
    _fixture_action(
        "test.argv_probe",
        "echo-argv",
        parameters=(
            _parameter("positional_text", ParameterKind.TEXT, positional_index=0),
            _parameter("multiline_text", ParameterKind.MULTILINE_TEXT, positional_index=1),
            _parameter("label", ParameterKind.TEXT, cli_flag="--label"),
            _parameter("item", ParameterKind.TEXT, cli_flag="--item", repeatable=True),
            _parameter("count", ParameterKind.INTEGER, cli_flag="--count", minimum=0, maximum=10),
            _parameter("ratio", ParameterKind.NUMBER, cli_flag="--ratio"),
            _parameter("verbose", ParameterKind.BOOLEAN, cli_flag="--verbose"),
            _parameter("mode", ParameterKind.ENUM, cli_flag="--mode", choices=("a", "b")),
            _parameter("input_file", ParameterKind.EXISTING_PATH_IN_REPO, cli_flag="--input", allowed_extensions=(".txt",)),
            _parameter("bank", ParameterKind.BANK_IDENTIFIER, cli_flag="--bank"),
        ),
        result=ResultSpec(renderer=ResultRenderer.JSON, parser=ResultParser.JSON_STDOUT),
    ),
    _fixture_action("test.fail", "fail", parameters=(_parameter("exit_code", ParameterKind.INTEGER, cli_flag="--exit-code", default=3),)),
    _fixture_action(
        "test.sleep",
        "sleep",
        parameters=(SECONDS_PARAMETER,),
        side_effect_class=SideEffectClass.LONG_COMPUTE,
        runtime_class=RuntimeClass.LONG_RUNNING,
        confirmation_text=LONG_SLEEP_CONFIRMATION,
    ),
    _fixture_action("test.sleep_on_gpu", "sleep", parameters=(SECONDS_PARAMETER,), exclusive_resource="gpu_slot"),
    _fixture_action("test.ignore_term", "ignore-term", parameters=(_parameter("seconds", ParameterKind.NUMBER, cli_flag="--seconds", default=60),)),
    _fixture_action("test.long_line", "long-line", parameters=(_parameter("bytes", ParameterKind.INTEGER, cli_flag="--bytes", default=10000),)),
    _fixture_action("test.json_stdout", "json-stdout", result=ResultSpec(renderer=ResultRenderer.JSON, parser=ResultParser.JSON_STDOUT)),
    _fixture_action(
        "test.json_file",
        "write-json-file",
        parameters=(OUTPUT_PARAMETER,),
        result=ResultSpec(
            renderer=ResultRenderer.JSON,
            parser=ResultParser.JSON_OUTPUT_FILE,
            result_file_parameter_name="output",
        ),
    ),
    _fixture_action(
        "test.csv_file",
        "write-csv-file",
        parameters=(OUTPUT_PARAMETER,),
        result=ResultSpec(renderer=ResultRenderer.TABLE, parser=ResultParser.CSV_OUTPUT_FILE, result_file_parameter_name="output"),
    ),
)
FIXTURE_REGISTRY: dict[str, ActionDefinition] = {action.action_id: action for action in FIXTURE_ACTIONS}
for _action in FIXTURE_ACTIONS:
    validate_action_definition(_action)


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    repository = tmp_path / "repo"
    (repository / "build").mkdir(parents=True)
    (repository / "docs").mkdir()
    (repository / "tests").symlink_to(REPOSITORY_ROOT / "tests", target_is_directory=True)
    return repository


@pytest.fixture
def job_manager(fake_repo: Path) -> Iterator[JobManager]:
    manager = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    yield manager
    manager.shutdown(cancel_running=True)


def _wait_for_job_state(manager: JobManager, job_id: str, expected_states: set[str], timeout_seconds: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        record = manager.get_job(job_id)
        if record["state"] in expected_states:
            return record
        if time.monotonic() > deadline:
            pytest.fail(f"job {job_id} is {record['state']!r} after {timeout_seconds} s; expected one of {sorted(expected_states)}")
        time.sleep(0.05)


def _wait_until_log_contains(manager: JobManager, job_id: str, expected_text: str, timeout_seconds: float = 20.0) -> None:
    """The child has installed its signal handler only after it prints this line; 'running' is reached earlier."""
    deadline = time.monotonic() + timeout_seconds
    while not any(line["text"] == expected_text for line in manager.read_log(job_id, 0, "both")["lines"]):
        assert time.monotonic() < deadline, f"job {job_id} never printed {expected_text!r}"
        time.sleep(0.05)


def _job_file_path(repository: Path, job_id: str) -> Path:
    return repository / "build" / "ffn_observatory" / "gui_jobs" / job_id / "job.json"


# ----- job runner -----------------------------------------------------------------------------------------------

def test_successful_job_records_log_lines_counts_and_persisted_files(job_manager: JobManager, fake_repo: Path) -> None:
    job = job_manager.submit("test.print_lines", {"count": 2}, confirmed=False)
    record = _wait_for_job_state(job_manager, job["job_id"], {"succeeded"})
    assert record["exit_code"] == 0
    assert record["stdout_line_count"] == 2
    assert record["last_log_line"] == "line 1"
    lines = job_manager.read_log(job["job_id"], after_line_number=0, stream="both")["lines"]
    assert [line["text"] for line in lines] == ["line 0", "line 1"]
    job_directory = _job_file_path(fake_repo, job["job_id"]).parent
    assert (job_directory / "stdout.log").read_text(encoding="utf-8") == "line 0\nline 1\n"
    persisted = json.loads(_job_file_path(fake_repo, job["job_id"]).read_text(encoding="utf-8"))
    assert persisted["state"] == "succeeded"


def test_failed_job_reports_exit_code_and_last_stderr_line(job_manager: JobManager) -> None:
    job = job_manager.submit("test.fail", {"exit_code": 7}, confirmed=False)
    record = _wait_for_job_state(job_manager, job["job_id"], {"failed"})
    assert record["exit_code"] == 7
    assert "code 7" in record["error_message"]
    assert "boom: deliberate test failure" in record["error_message"]


def test_argv_values_reach_the_child_literally(job_manager: JobManager, fake_repo: Path) -> None:
    (fake_repo / "docs" / "input.txt").write_text("x", encoding="utf-8")
    hostile_label = "-rf /; echo $(whoami) `id` | cat & ~"
    hostile_positional = "hello; rm -rf ~ && echo $HOME"
    multiline = "first line\n--second-line\n\"quoted\" 'single'"
    job = job_manager.submit(
        "test.argv_probe",
        {
            "positional_text": hostile_positional,
            "multiline_text": multiline,
            "label": hostile_label,
            "item": ["x", "y--z"],
            "count": 4,
            "ratio": 0.5,
            "verbose": True,
            "mode": "b",
            "input_file": "docs/input.txt",
            "bank": "layer:0/routed:1",
        },
        confirmed=False,
    )
    record = _wait_for_job_state(job_manager, job["job_id"], {"succeeded"})
    received = record["result"]["parsed"]
    assert f"--label={hostile_label}" in received
    assert "--item" in received and "x" in received and "y--z" in received
    assert "--count=4" in received and "--mode=b" in received and "--verbose" in received
    assert hostile_positional in received
    assert multiline in received
    assert f"--input={fake_repo.resolve() / 'docs' / 'input.txt'}" in received


@pytest.mark.parametrize(
    ("parameter_values", "rejected_parameter"),
    [
        ({"positional_text": "-rf"}, "positional_text"),
        ({"positional_text": "bad\x00byte"}, "positional_text"),
        ({"positional_text": "ok", "mode": "c"}, "mode"),
        ({"positional_text": "ok", "count": 11}, "count"),
        ({"positional_text": "ok", "input_file": "../outside.txt"}, "input_file"),
        ({"positional_text": "ok", "unknown_option": "x"}, "unknown_option"),
        ({"positional_text": "ok", "item": ["-x"]}, "item"),
    ],
)
def test_bad_parameter_values_are_refused_with_the_parameter_name(
    job_manager: JobManager, parameter_values: dict[str, Any], rejected_parameter: str
) -> None:
    with pytest.raises(GuiRequestRejected) as refusal:
        job_manager.submit("test.argv_probe", parameter_values, confirmed=False)
    assert refusal.value.status_code == 400
    assert refusal.value.parameter_name == rejected_parameter
    assert refusal.value.error_code == "invalid_parameter"


def test_unknown_action_and_unknown_job_are_explicit_404s(job_manager: JobManager) -> None:
    with pytest.raises(GuiRequestRejected) as unknown_action:
        job_manager.submit("test.does_not_exist", {}, confirmed=False)
    assert unknown_action.value.status_code == 404
    with pytest.raises(GuiRequestRejected) as unknown_job:
        job_manager.get_job("job_0000000000000000")
    assert unknown_job.value.error_code == "job_not_found"
    with pytest.raises(GuiRequestRejected) as traversal:
        job_manager.get_job("../../etc")
    assert traversal.value.error_code == "job_not_found"


def test_long_compute_action_needs_confirmation_and_states_what_it_does(job_manager: JobManager) -> None:
    with pytest.raises(GuiRequestRejected) as refusal:
        job_manager.submit("test.sleep", {"seconds": 0}, confirmed=False)
    assert refusal.value.status_code == 409
    assert refusal.value.error_code == "needs_confirmation"
    assert refusal.value.to_error_envelope()["confirmation_text"] == LONG_SLEEP_CONFIRMATION
    job = job_manager.submit("test.sleep", {"seconds": 0}, confirmed=True)
    _wait_for_job_state(job_manager, job["job_id"], {"succeeded"})


def test_cancel_running_job_sends_sigterm_and_records_cancelled(job_manager: JobManager) -> None:
    job = job_manager.submit("test.sleep", {"seconds": 60}, confirmed=True)
    _wait_for_job_state(job_manager, job["job_id"], {"running"})
    job_manager.cancel(job["job_id"])
    record = _wait_for_job_state(job_manager, job["job_id"], {"cancelled"}, timeout_seconds=10)
    assert record["error_message"] == "Cancelled by the user."


def test_cancel_escalates_to_sigkill_when_sigterm_is_ignored(job_manager: JobManager) -> None:
    job = job_manager.submit("test.ignore_term", {"seconds": 60}, confirmed=False)
    _wait_for_job_state(job_manager, job["job_id"], {"running"})
    _wait_until_log_contains(job_manager, job["job_id"], "ignoring SIGTERM")
    started_cancel_at = time.monotonic()
    job_manager.cancel(job["job_id"])
    record = _wait_for_job_state(job_manager, job["job_id"], {"cancelled"}, timeout_seconds=15)
    elapsed_seconds = time.monotonic() - started_cancel_at
    assert record["exit_code"] == -signal.SIGKILL
    assert 4.5 <= elapsed_seconds <= 14.0


def test_job_flood_queues_beyond_the_compute_limit_and_starts_queued_jobs_in_order(job_manager: JobManager) -> None:
    jobs = [job_manager.submit("test.sleep", {"seconds": 60}, confirmed=True) for _ in range(4)]
    running_ids = [job["job_id"] for job in jobs[:2]]
    for job_id in running_ids:
        _wait_for_job_state(job_manager, job_id, {"running"})
    queued_ids = [job["job_id"] for job in jobs[2:]]
    assert [job_manager.get_job(job_id)["state"] for job_id in queued_ids] == ["queued", "queued"]
    job_manager.cancel(queued_ids[0])
    assert job_manager.get_job(queued_ids[0])["state"] == "cancelled"
    job_manager.cancel(running_ids[0])
    _wait_for_job_state(job_manager, queued_ids[1], {"running"})
    _wait_for_job_state(job_manager, running_ids[0], {"cancelled"}, timeout_seconds=10)
    for job_id in running_ids[1:] + [queued_ids[1]]:
        job_manager.cancel(job_id)


def test_exclusive_resource_refuses_a_second_job_while_the_first_is_active(job_manager: JobManager) -> None:
    first = job_manager.submit("test.sleep_on_gpu", {"seconds": 60}, confirmed=False)
    _wait_for_job_state(job_manager, first["job_id"], {"running"})
    with pytest.raises(GuiRequestRejected) as busy:
        job_manager.submit("test.sleep_on_gpu", {"seconds": 1}, confirmed=False)
    assert busy.value.status_code == 409
    assert busy.value.error_code == "resource_busy"
    job_manager.cancel(first["job_id"])
    _wait_for_job_state(job_manager, first["job_id"], {"cancelled"}, timeout_seconds=10)


def test_killing_the_child_process_marks_the_job_failed_with_its_signal(job_manager: JobManager, fake_repo: Path) -> None:
    job = job_manager.submit("test.sleep", {"seconds": 60}, confirmed=True)
    _wait_for_job_state(job_manager, job["job_id"], {"running"})
    process_group_id = json.loads(_job_file_path(fake_repo, job["job_id"]).read_text(encoding="utf-8"))["process_group_id"]
    os.killpg(process_group_id, signal.SIGKILL)
    record = _wait_for_job_state(job_manager, job["job_id"], {"failed"}, timeout_seconds=10)
    assert record["exit_code"] == -signal.SIGKILL


def test_long_lines_are_truncated_with_a_marker(job_manager: JobManager) -> None:
    job = job_manager.submit("test.long_line", {"bytes": 20000}, confirmed=False)
    _wait_for_job_state(job_manager, job["job_id"], {"succeeded"})
    text = job_manager.read_log(job["job_id"], after_line_number=0, stream="stdout")["lines"][0]["text"]
    assert text.endswith("[line truncated at 8192 bytes]")
    assert len(text) < 8192 + 60


def test_json_stdout_and_json_output_file_results_are_parsed(job_manager: JobManager, fake_repo: Path) -> None:
    stdout_job = job_manager.submit("test.json_stdout", {}, confirmed=False)
    stdout_record = _wait_for_job_state(job_manager, stdout_job["job_id"], {"succeeded"})
    assert stdout_record["result"]["parsed"] == {"answer": 42, "labels": ["[host]"]}
    assert stdout_record["result"]["parse_error"] is None

    file_job = job_manager.submit("test.json_file", {"output": "build/result.json"}, confirmed=False)
    file_record = _wait_for_job_state(job_manager, file_job["job_id"], {"succeeded"})
    assert file_record["result"]["parsed"] == {"written": True}
    assert file_record["result"]["artifacts"] == [{"label": "Output", "path": "build/result.json", "kind": "file"}]
    assert (fake_repo / "build" / "result.json").is_file()

    csv_job = job_manager.submit("test.csv_file", {"output": "build/table.csv"}, confirmed=False)
    csv_record = _wait_for_job_state(job_manager, csv_job["job_id"], {"succeeded"})
    assert csv_record["result"]["parsed"] == {"columns": ["name", "value"], "rows": [["alpha", "1"]], "truncated": False}


def test_new_output_path_outside_build_or_already_present_is_refused(job_manager: JobManager, fake_repo: Path) -> None:
    with pytest.raises(GuiRequestRejected) as outside_build:
        job_manager.submit("test.json_file", {"output": "docs/result.json"}, confirmed=False)
    assert outside_build.value.error_code == "invalid_parameter"
    (fake_repo / "build" / "taken.json").write_text("{}", encoding="utf-8")
    with pytest.raises(GuiRequestRejected) as taken:
        job_manager.submit("test.json_file", {"output": "build/taken.json"}, confirmed=False)
    assert "already exists" in taken.value.message


def test_event_stream_is_ordered_and_resumes_after_the_last_event_id(job_manager: JobManager) -> None:
    job = job_manager.submit("test.print_lines", {"count": 3}, confirmed=False)
    events = list(job_manager.subscribe(job["job_id"], heartbeat_seconds=0.2))
    event_ids = [event["event_id"] for event in events]
    assert event_ids == list(range(1, len(events) + 1))
    assert [event["kind"] for event in events][-1] == "state"
    assert events[-1]["state"] == "succeeded"
    assert [event["text"] for event in events if event["kind"] == "log"] == ["line 0", "line 1", "line 2"]
    resumed = list(job_manager.subscribe(job["job_id"], after_event_id=event_ids[1], heartbeat_seconds=0.2))
    assert [event["event_id"] for event in resumed] == event_ids[2:]


def test_queued_job_is_cancelled_without_starting_a_process(job_manager: JobManager) -> None:
    running = [job_manager.submit("test.sleep", {"seconds": 60}, confirmed=True) for _ in range(2)]
    queued = job_manager.submit("test.sleep", {"seconds": 60}, confirmed=True)
    assert job_manager.get_job(queued["job_id"])["state"] == "queued"
    cancelled = job_manager.cancel(queued["job_id"])
    assert cancelled["state"] == "cancelled"
    assert cancelled["started_at_utc"] is None
    for job in running:
        job_manager.cancel(job["job_id"])


def test_reconcile_marks_jobs_interrupted_after_the_server_process_is_killed(fake_repo: Path) -> None:
    host_environment = {**os.environ, "PYTHONPATH": str(REPOSITORY_ROOT)}
    host = subprocess.Popen(
        [sys.executable, "-m", "tests.test_ffn_gui_backend", "host-manager", str(fake_repo)],
        cwd=REPOSITORY_ROOT,
        env=host_environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        announcement = host.stdout.readline().split()
        assert announcement[0] == "JOB", f"host did not start a job: {announcement!r}"
        job_id = announcement[1]
        job_file = _job_file_path(fake_repo, job_id)
        process_group_id = json.loads(job_file.read_text(encoding="utf-8"))["process_group_id"]
        assert process_group_id is not None
        os.killpg(process_group_id, signal.SIGKILL)
        host.kill()
        host.wait(timeout=10)
    finally:
        if host.poll() is None:
            host.kill()
            host.wait(timeout=10)
    restarted_manager = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    assert restarted_manager.reconcile_on_startup() == [job_id]
    record = restarted_manager.get_job(job_id)
    assert record["state"] == "interrupted"
    assert "stopped before this job finished" in record["error_message"]
    state_events = [event for event in restarted_manager.subscribe(job_id, heartbeat_seconds=0.2) if event["kind"] == "state"]
    assert state_events[-1]["state"] == "interrupted"


def _write_legacy_job(fake_repo: Path, job_id: str, state: str, stdout_text: str, stderr_text: str) -> None:
    """The persisted layout from INTERFACES.md without events.jsonl: job.json plus the two mirror logs."""
    job_directory = _job_file_path(fake_repo, job_id).parent
    job_directory.mkdir(parents=True)
    (job_directory / "stdout.log").write_text(stdout_text, encoding="utf-8")
    (job_directory / "stderr.log").write_text(stderr_text, encoding="utf-8")
    document = {
        "job_id": job_id, "action_id": "test.print_lines", "title": "Legacy", "state": state,
        "side_effect_class": "read_only", "argv_display": ["python"], "parameters": {},
        "created_at_utc": "2026-11-13T00:00:00.000+00:00", "exit_code": 0, "elapsed_seconds": 1.0,
        "stdout_line_count": stdout_text.count("\n"), "stderr_line_count": stderr_text.count("\n"),
    }
    (job_directory / "job.json").write_text(json.dumps(document), encoding="utf-8")


def test_job_without_events_file_is_rebuilt_from_its_mirror_logs(fake_repo: Path) -> None:
    markup_line = '<script>document.title="pwned"</script>'
    _write_legacy_job(fake_repo, "legacy_job_1", "succeeded", markup_line + "\nsecond\n", "warning\n")
    manager = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    assert manager.get_job("legacy_job_1")["state"] == "succeeded"
    lines = manager.read_log("legacy_job_1", 0, "both")["lines"]
    assert [(line["line_number"], line["stream"], line["text"]) for line in lines] == [
        (1, "stdout", markup_line), (2, "stdout", "second"), (3, "stderr", "warning"),
    ]
    assert manager.read_log("legacy_job_1", 1, "stdout")["lines"][0]["text"] == "second"
    events = list(manager.subscribe("legacy_job_1", heartbeat_seconds=0.2))
    assert events[-1]["kind"] == "state" and events[-1]["state"] == "succeeded"
    assert (fake_repo / "build" / "ffn_observatory" / "gui_jobs" / "legacy_job_1" / "events.jsonl").is_file()


def test_job_document_with_unknown_keys_loads_and_damaged_document_fails_fast(fake_repo: Path) -> None:
    _write_legacy_job(fake_repo, "legacy_job_2", "failed", "", "")
    job_file = _job_file_path(fake_repo, "legacy_job_2")
    document = json.loads(job_file.read_text(encoding="utf-8"))
    del document["title"]
    job_file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))


def test_event_memory_is_capped_and_older_events_are_read_back_from_disk(tmp_path: Path) -> None:
    event_log = _JobEventLog(tmp_path / "events.jsonl", maximum_events_held_in_memory=5)
    for index in range(20):
        event_log.append_event("log", {"stream": "stdout", "text": f"line {index}"})
    assert len(event_log._held_events) == 5
    assert [event["event_id"] for event in event_log.events_after(0)] == list(range(1, 21))
    assert [event["event_id"] for event in event_log.events_after(17)] == [18, 19, 20]
    assert [event["line_number"] for event in event_log.log_events_after(2, "stdout", 3)] == [3, 4, 5]
    assert event_log.text_lines_for_stream("stdout")[0] == "line 0"
    assert event_log.wait_for_events_after(19, 0.01) is True


def test_second_manager_on_the_same_checkout_is_read_only_for_reconcile(fake_repo: Path) -> None:
    first = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    assert first.owns_jobs_directory
    _write_legacy_job(fake_repo, "stale_running_1", "running", "", "")
    second = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    assert not second.owns_jobs_directory
    assert second.reconcile_on_startup() == []
    assert second.get_job("stale_running_1")["state"] == "running"
    with pytest.raises(GuiRequestRejected) as owned_elsewhere:
        second.cancel("stale_running_1")
    assert owned_elsewhere.value.error_code == "job_owned_by_another_server"
    first.close()


def test_live_job_of_another_server_is_not_marked_interrupted(fake_repo: Path) -> None:
    owner = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    live_job = owner.submit("test.sleep", {"seconds": 60}, confirmed=True)
    _wait_for_job_state(owner, live_job["job_id"], {"running"})
    owner.close()  # the first server exits without stopping its job; the job's process group is still alive
    successor = JobManager(fake_repo, FIXTURE_REGISTRY, RepositorySandbox(fake_repo))
    assert successor.owns_jobs_directory
    assert successor.reconcile_on_startup() == []
    assert successor.get_job(live_job["job_id"])["state"] == "running"
    os.killpg(json.loads(_job_file_path(fake_repo, live_job["job_id"]).read_text(encoding="utf-8"))["process_group_id"], signal.SIGKILL)
    successor.close()


# ----- security helpers and sandbox ------------------------------------------------------------------------------

def test_session_token_compare_rejects_missing_and_wrong_values() -> None:
    assert session_token_matches(TEST_SESSION_TOKEN, TEST_SESSION_TOKEN)
    assert not session_token_matches(None, TEST_SESSION_TOKEN)
    assert not session_token_matches("g" * 64, TEST_SESSION_TOKEN)


@pytest.mark.parametrize(
    ("host_header", "allowed"),
    [("127.0.0.1:8000", True), ("localhost:8000", True), ("evil.example:8000", False), ("127.0.0.1:9", False), (None, False)],
)
def test_host_header_must_be_loopback_with_the_server_port(host_header: str | None, allowed: bool) -> None:
    assert is_allowed_host_header(host_header, 8000) is allowed


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [("http://127.0.0.1:8000", True), ("http://localhost:8000", True), ("https://127.0.0.1:8000", False), ("null", False), ("http://evil.example", False)],
)
def test_origin_header_must_be_the_loopback_origin(origin: str, allowed: bool) -> None:
    assert is_allowed_origin_header(origin, 8000) is allowed


def test_json_body_rules_content_type_length_cap_and_object_shape() -> None:
    import io

    with pytest.raises(GuiRequestRejected) as wrong_type:
        read_bounded_json_request_body("text/plain", "2", io.BytesIO(b"{}"))
    assert wrong_type.value.status_code == 415
    with pytest.raises(GuiRequestRejected) as too_big:
        read_bounded_json_request_body("application/json", str(1024 * 1024 + 1), io.BytesIO(b""))
    assert too_big.value.status_code == 413
    with pytest.raises(GuiRequestRejected) as short:
        read_bounded_json_request_body("application/json", "10", io.BytesIO(b"{}"))
    assert short.value.error_code == "incomplete_body"
    with pytest.raises(GuiRequestRejected) as not_object:
        parse_json_object_body(b"[1, 2]")
    assert not_object.value.error_code == "json_body_must_be_object"
    assert parse_json_object_body(b'{"a": 1}') == {"a": 1}


def test_sandbox_refuses_escapes_private_and_denied_extensions(fake_repo: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text("{}", encoding="utf-8")
    (fake_repo / "escape").symlink_to(outside, target_is_directory=True)
    (fake_repo / "docs" / "model.pt").write_bytes(b"weights")
    (fake_repo / "docs" / "model.safetensors").write_bytes(b"weights")
    (fake_repo / "docs" / "game.rom").write_bytes(b"rom")
    (fake_repo / "docs" / "notes.json").write_text("{}", encoding="utf-8")
    (fake_repo / "eclipse_private").mkdir()
    (fake_repo / "eclipse_private" / "calculator.json").write_text("{}", encoding="utf-8")
    (fake_repo / ".hidden").write_text("x", encoding="utf-8")
    (fake_repo / ".gitignore").write_text("x", encoding="utf-8")
    sandbox = RepositorySandbox(fake_repo)

    listing = sandbox.list_directory(None)
    names = [entry["name"] for entry in listing["entries"]]
    assert "eclipse_private" not in names and ".hidden" not in names
    assert ".gitignore" in names
    assert "escape" not in names, "a symlink that leaves the sandbox must not be listed"

    for escaping_path in ("../outside/secret.json", str(outside / "secret.json"), "escape/secret.json"):
        with pytest.raises(ValueError):
            sandbox.read_allowed_file(escaping_path)
    for denied_path in ("eclipse_private/calculator.json", "docs/model.pt", "docs/model.safetensors", "docs/game.rom"):
        with pytest.raises(ValueError):
            sandbox.read_allowed_file(denied_path)
    assert sandbox.read_allowed_file("docs/notes.json").content_type.startswith("application/json")


def test_sandbox_read_is_capped_at_five_mebibytes(fake_repo: Path) -> None:
    (fake_repo / "docs" / "big.txt").write_bytes(b"a" * (5 * 1024 * 1024 + 1))
    with pytest.raises(GuiRequestRejected) as too_large:
        RepositorySandbox(fake_repo).read_allowed_file("docs/big.txt")
    assert too_large.value.status_code == 413


def test_new_folder_is_made_only_strictly_inside_build(fake_repo: Path, tmp_path: Path) -> None:
    sandbox = RepositorySandbox(fake_repo)
    created = sandbox.create_new_folder_inside_build("build/run_2026_11_13")
    assert created == (fake_repo / "build" / "run_2026_11_13").resolve()
    assert created.is_dir()
    assert sandbox.create_new_folder_inside_build("build/run_2026_11_13/nested").is_dir()

    refused_cases = {
        "build": 403,                                  # build/ itself is not a new folder
        "docs/new_folder": 403,                        # outside build/
        "../outside_folder": 403,                      # escapes the repository
        "build/run_2026_11_13": 409,                   # already exists
        "build/missing_parent/new_folder": 400,        # the parent must already exist
        "build/eclipse_private/new_folder": 403,       # denied name
    }
    for refused_path, expected_status in refused_cases.items():
        with pytest.raises(GuiRequestRejected) as refusal:
            sandbox.create_new_folder_inside_build(refused_path)
        assert refusal.value.status_code == expected_status, refused_path
    assert not (fake_repo / "docs" / "new_folder").exists()


def test_extra_allowed_roots_come_from_gui_config_and_malformed_config_fails(fake_repo: Path, tmp_path: Path) -> None:
    extra = tmp_path / "extra_root"
    extra.mkdir()
    config_path = fake_repo / "build" / "ffn_observatory" / "gui_config.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps({"extra_allowed_roots": [str(extra)]}), encoding="utf-8")
    sandbox = RepositorySandbox(fake_repo, read_extra_allowed_roots_from_config(fake_repo))
    assert sandbox.resolve_existing_path(str(extra)) == extra.resolve()
    config_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_extra_allowed_roots_from_config(fake_repo)


def test_new_outputs_must_be_inside_build(fake_repo: Path) -> None:
    sandbox = RepositorySandbox(fake_repo)
    assert sandbox.resolve_new_output_path("build/new_run").parent == (fake_repo / "build").resolve()
    with pytest.raises(ValueError, match="inside build"):
        sandbox.resolve_new_output_path("docs/new_run")
    with pytest.raises(ValueError, match="inside build"):
        sandbox.resolve_new_output_path("build")


# ----- HTTP API ----------------------------------------------------------------------------------------------------

@pytest.fixture
def http_server(fake_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setattr(observatory_app, "load_all_actions", lambda: dict(FIXTURE_REGISTRY))
    server = create_server(fake_repo / "build", port=0, repository_root=fake_repo, session_token=TEST_SESSION_TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _request(
    server: Any,
    method: str,
    path: str,
    *,
    token: str | None = TEST_SESSION_TOKEN,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=20)
    request_headers: dict[str, str] = {}
    if token is not None:
        request_headers["X-Observatory-Token"] = token
    body = raw_body
    if json_body is not None:
        body = json.dumps(json_body).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    if body is not None:
        request_headers.setdefault("Content-Type", "application/json")
        request_headers.setdefault("Content-Length", str(len(body)))
    request_headers.update(headers or {})
    connection.request(method, path, body=body, headers=request_headers)
    response = connection.getresponse()
    payload = response.read()
    connection.close()
    return response.status, dict(response.getheaders()), payload


def _json(payload: bytes) -> Any:
    return json.loads(payload)


def _parse_server_sent_events(text: str) -> list[dict[str, str]]:
    frames = []
    for block in text.strip().split("\n\n"):
        frame: dict[str, str] = {}
        for line in block.splitlines():
            field_name, _, field_value = line.partition(": ")
            frame[field_name] = field_value
        if frame:
            frames.append(frame)
    return frames


def test_index_page_gets_the_session_token_and_keeps_viewer_markers(http_server: Any) -> None:
    status, headers, body = _request(http_server, "GET", "/", token=None)
    html = body.decode("utf-8")
    assert status == 200
    assert f'<meta name="observatory-session-token" content="{TEST_SESSION_TOKEN}">' in html
    assert "2D activation heatmap" in html
    assert headers["Cache-Control"] == "no-store"


def test_gui_api_requires_the_session_token(http_server: Any) -> None:
    status, _, body = _request(http_server, "GET", "/api/actions", token=None)
    assert status == 401
    assert _json(body)["code"] == "invalid_session_token"
    assert _request(http_server, "GET", "/api/actions", token="wrong")[0] == 401
    status, _, body = _request(http_server, "GET", "/api/actions")
    assert status == 200
    assert {"test.print_lines", "test.sleep"} <= {action["action_id"] for action in _json(body)["actions"]}


def test_bad_host_header_is_refused_on_every_route(http_server: Any) -> None:
    status, _, body = _request(http_server, "GET", "/api/health", token=None, headers={"Host": "evil.example:80"})
    assert status == 403
    assert _json(body)["code"] == "host_not_allowed"


def test_bad_origin_header_is_refused(http_server: Any) -> None:
    status, _, body = _request(http_server, "GET", "/api/actions", headers={"Origin": "http://evil.example"})
    assert status == 403
    assert _json(body)["code"] == "origin_not_allowed"


def test_post_requires_json_content_type_and_a_bounded_body(http_server: Any) -> None:
    status, _, body = _request(http_server, "POST", "/api/jobs", headers={"Content-Type": "text/plain"}, raw_body=b"{}")
    assert status == 415
    assert _json(body)["code"] == "unsupported_media_type"
    status, _, body = _request(
        http_server, "POST", "/api/jobs", headers={"Content-Length": str(2 * 1024 * 1024)}, raw_body=b"{}"
    )
    assert status == 413
    assert _json(body)["code"] == "body_too_large"
    status, _, body = _request(http_server, "POST", "/api/jobs", raw_body=b"{not json")
    assert status == 400
    assert _json(body)["code"] == "invalid_json"


def test_post_without_token_is_refused_before_the_body_is_read(http_server: Any) -> None:
    status, _, body = _request(http_server, "POST", "/api/jobs", token=None, json_body={"action_id": "test.print_lines"})
    assert status == 401
    assert _json(body)["code"] == "invalid_session_token"


def test_job_lifecycle_over_http_with_sse_and_log_polling(http_server: Any) -> None:
    status, _, body = _request(http_server, "POST", "/api/jobs", json_body={"action_id": "test.print_lines", "parameters": {"count": 2}})
    assert status == 201
    job = _json(body)
    job_id = job["job_id"]
    assert job["state"] in {"queued", "running", "succeeded"}

    status, headers, stream_body = _request(http_server, "GET", f"/api/jobs/{job_id}/events")
    assert status == 200
    assert headers["Content-Type"].startswith("text/event-stream")
    frames = _parse_server_sent_events(stream_body.decode("utf-8"))
    frame_ids = [int(frame["id"]) for frame in frames if "id" in frame]
    assert frame_ids == sorted(frame_ids) and len(set(frame_ids)) == len(frame_ids)
    assert frames[-1]["event"] == "state"
    assert json.loads(frames[-1]["data"])["state"] == "succeeded"

    status, _, resumed_body = _request(
        http_server, "GET", f"/api/jobs/{job_id}/events", headers={"Last-Event-ID": str(frame_ids[1])}
    )
    resumed_frames = _parse_server_sent_events(resumed_body.decode("utf-8"))
    assert [int(frame["id"]) for frame in resumed_frames if "id" in frame] == frame_ids[2:]

    status, _, log_body = _request(http_server, "GET", f"/api/jobs/{job_id}/log?after_line=0&stream=stdout")
    assert [line["text"] for line in _json(log_body)["lines"]] == ["line 0", "line 1"]
    status, _, listed_body = _request(http_server, "GET", "/api/jobs?state=succeeded&limit=5")
    assert job_id in [listed["job_id"] for listed in _json(listed_body)["jobs"]]


def test_cancel_over_http_and_invalid_job_ids_are_explicit(http_server: Any) -> None:
    status, _, body = _request(http_server, "POST", "/api/jobs", json_body={"action_id": "test.sleep", "parameters": {"seconds": 60}, "confirmed": True})
    assert status == 201
    job_id = _json(body)["job_id"]
    status, _, _ = _request(http_server, "POST", f"/api/jobs/{job_id}/cancel", json_body={})
    assert status == 200
    deadline = time.monotonic() + 10
    while _json(_request(http_server, "GET", f"/api/jobs/{job_id}")[2])["state"] != "cancelled":
        assert time.monotonic() < deadline, "job did not reach cancelled within 10 s"
        time.sleep(0.05)
    status, _, body = _request(http_server, "GET", "/api/jobs/job_0000000000000000")
    assert status == 404
    assert _json(body)["code"] == "job_not_found"
    status, _, body = _request(http_server, "GET", "/api/jobs/..%2F..%2Fetc")
    assert status == 404
    assert _json(body)["code"] == "job_not_found"


def test_needs_confirmation_and_unknown_action_errors_over_http(http_server: Any) -> None:
    status, _, body = _request(http_server, "POST", "/api/jobs", json_body={"action_id": "test.sleep", "parameters": {"seconds": 1}})
    assert status == 409
    envelope = _json(body)
    assert envelope["code"] == "needs_confirmation"
    assert envelope["confirmation_text"]
    status, _, body = _request(http_server, "POST", "/api/jobs", json_body={"action_id": "test.nope"})
    assert status == 404
    assert _json(body)["code"] == "unknown_action"
    status, _, body = _request(http_server, "POST", "/api/jobs", json_body={"action_id": "test.print_lines", "parameters": {"count": "x"}})
    assert status == 400
    assert _json(body)["parameter"] == "count"


def test_fs_list_and_read_routes_apply_the_sandbox(http_server: Any, fake_repo: Path) -> None:
    (fake_repo / "docs" / "notes.txt").write_text("hello", encoding="utf-8")
    (fake_repo / "docs" / "weights.pt").write_bytes(b"x")
    status, _, body = _request(http_server, "GET", "/api/fs/list?path=docs")
    assert status == 200
    assert {entry["name"] for entry in _json(body)["entries"]} == {"notes.txt", "weights.pt"}
    status, _, body = _request(http_server, "GET", "/api/fs/list?path=../")
    assert status == 403
    assert _json(body)["code"] == "path_outside_sandbox"
    status, headers, body = _request(http_server, "GET", "/api/fs/read?path=docs/notes.txt")
    assert status == 200
    assert body == b"hello"
    assert headers["Content-Security-Policy"] == "sandbox; default-src 'none'"
    assert headers["X-Content-Type-Options"] == "nosniff"
    status, _, body = _request(http_server, "GET", "/api/fs/read?path=docs/weights.pt")
    assert status == 403
    assert _json(body)["code"] == "extension_not_readable"
    status, _, body = _request(http_server, "GET", "/api/fs/read?path=docs/missing.txt")
    assert status == 404
    status, _, body = _request(http_server, "GET", "/api/fs/read?path=eclipse_private/x.json")
    assert status == 403
    assert _json(body)["code"] == "path_denied"


def test_environment_route_reports_501_until_the_doctor_is_installed(http_server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(observatory_app, "find_spec", lambda name: None)
    status, _, body = _request(http_server, "GET", "/api/environment")
    assert status == 501
    assert _json(body)["code"] == "environment_check_not_available"


def test_server_state_and_switch_run_hot_swap_the_active_root(http_server: Any, fake_repo: Path) -> None:
    status, _, body = _request(http_server, "GET", "/api/server/state")
    assert status == 200
    state = _json(body)
    assert state["repository_root_name"] == fake_repo.name
    assert state["port"] == http_server.server_port
    other_run_root = fake_repo / "build" / "other_runs"
    other_run_root.mkdir()
    status, _, body = _request(http_server, "POST", "/api/server/switch-run", json_body={"run_path": "build/other_runs"})
    assert status == 200
    assert _json(body)["runs"] == []
    assert _json(_request(http_server, "GET", "/api/server/state")[2])["active_run_path"] == "build/other_runs"
    status, _, body = _request(http_server, "POST", "/api/server/switch-run", json_body={"run_path": "../"})
    assert status == 403
    assert _json(body)["code"] == "path_outside_sandbox"


def test_delete_rename_and_clear_runs_routes(http_server: Any, fake_repo: Path) -> None:
    build_dir = fake_repo / "build" / "ffn_observatory"
    build_dir.mkdir(parents=True, exist_ok=True)

    def _make_run(dir_path: Path, rid: str) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        (dir_path / "manifest.json").write_text(json.dumps({"run_id": rid, "status": "completed"}), encoding="utf-8")
        with sqlite3.connect(dir_path / "stats.sqlite") as conn:
            conn.execute("CREATE TABLE runs (run_id TEXT, status TEXT, last_committed_batch INT, schema_version INT)")
            conn.execute("CREATE TABLE committed_batches (batch_index INT)")
            conn.execute("INSERT INTO runs VALUES (?, 'completed', 1, 1)", (rid,))

    run_dir = build_dir / "test-run"
    _make_run(run_dir, "test-run")

    # 1. Rename run
    status, _, body = _request(http_server, "POST", "/api/server/rename-run", json_body={"run_path": "build/ffn_observatory/test-run", "new_name": "renamed-run"})
    assert status == 200
    assert _json(body)["status"] == "renamed"
    assert not (build_dir / "test-run").exists()
    assert (build_dir / "renamed-run").is_dir()

    # 1b. Rename validation
    status, _, body = _request(http_server, "POST", "/api/server/rename-run", json_body={"run_path": "../", "new_name": "bad"})
    assert status == 403
    status, _, body = _request(http_server, "POST", "/api/server/rename-run", json_body={"run_path": "build/ffn_observatory/renamed-run", "new_name": "bad/slash"})
    assert status == 400

    # 2. Delete run
    status, _, body = _request(http_server, "POST", "/api/server/delete-run", json_body={"run_path": "build/ffn_observatory/renamed-run"})
    assert status == 200
    assert _json(body)["status"] == "deleted"
    assert not (build_dir / "renamed-run").exists()

    # 2b. Delete validation
    status, _, body = _request(http_server, "POST", "/api/server/delete-run", json_body={"run_path": "../"})
    assert status == 403

    # 3. Clear runs
    run_a = build_dir / "run-a"
    _make_run(run_a, "run-a")
    run_b = build_dir / "run-b"
    _make_run(run_b, "run-b")
    status, _, body = _request(http_server, "POST", "/api/server/clear-runs", json_body={})
    assert status == 200
    assert len(_json(body)["deleted_runs"]) == 2
    assert not run_a.exists() and not run_b.exists()


def test_shutdown_route_stops_the_server(fake_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(observatory_app, "load_all_actions", lambda: dict(FIXTURE_REGISTRY))
    server = create_server(fake_repo / "build", port=0, repository_root=fake_repo, session_token=TEST_SESSION_TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    status, _, body = _request(server, "POST", "/api/server/shutdown", json_body={})
    assert status == 200
    assert _json(body) == {"status": "shutting_down"}
    thread.join(timeout=10)
    assert not thread.is_alive()
    server.server_close()


def test_unknown_gui_routes_return_the_error_envelope(http_server: Any) -> None:
    status, _, body = _request(http_server, "GET", "/api/jobs/job_0000000000000000/unknown")
    assert status == 404
    assert set(_json(body)) == {"error", "parameter", "code"}
    status, _, body = _request(http_server, "POST", "/api/nothing-here", json_body={})
    assert status == 404
    assert _json(body)["code"] == "not_found"


def test_static_viewer_files_hide_typings_and_package_files(http_server: Any) -> None:
    assert _request(http_server, "GET", "/gui-contract.d.ts", token=None)[0] == 404
    assert _request(http_server, "GET", "/package.json", token=None)[0] == 404
    status, headers, _ = _request(http_server, "GET", "/viewer.js", token=None)
    assert status == 200
    assert headers["Content-Type"].startswith("text/javascript")


def test_gui_request_rejection_envelope_has_the_three_keys() -> None:
    envelope = GuiRequestRejected(409, "resource_busy", "busy", parameter_name=None, extra_fields={"extra": 1}).to_error_envelope()
    assert envelope == {"error": "busy", "parameter": None, "code": "resource_busy", "extra": 1}


if __name__ == "__main__":
    # Host mode for the crash test: a manager in its own process that submits one long job and waits to be killed.
    if sys.argv[1:2] == ["host-manager"]:
        host_repository = Path(sys.argv[2])
        host_manager = JobManager(host_repository, FIXTURE_REGISTRY, RepositorySandbox(host_repository))
        announced_job = host_manager.submit("test.sleep", {"seconds": 60}, confirmed=True)
        print(f"JOB {announced_job['job_id']}", flush=True)
        time.sleep(3600)
