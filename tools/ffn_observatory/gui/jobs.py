"""Job runner for GUI actions (INTERFACES.md sections 2 and 3).

Each action runs as a subprocess with an argv LIST (shell=False), in its own process group so cancel can stop the whole
tree. Records live in build/ffn_observatory/gui_jobs/<job_id>/: job.json (atomic rewrite), stdout.log and stderr.log
(plain-text mirrors), and events.jsonl (the ordered event stream that powers the log API and Server-Sent Events).
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from tools.ffn_observatory.gui.fs_sandbox import MAXIMUM_READ_BYTES, RepositorySandbox
from tools.ffn_observatory.gui.registry import (
    ActionDefinition,
    ParameterKind,
    ParameterValidationError,
    ResultParser,
    RuntimeClass,
    SideEffectClass,
    build_argv_list,
    validate_parameter_values,
)
from tools.ffn_observatory.gui.security import GuiRequestRejected

DEFAULT_MAXIMUM_COMPUTE_JOBS = 2
CANCEL_GRACE_SECONDS = 5.0
MAXIMUM_LOG_LINE_BYTES = 8192
LOG_LINE_TRUNCATION_MARKER = " [line truncated at 8192 bytes]"
MAXIMUM_RAW_READ_CHUNK_BYTES = 64 * 1024
LOG_PAGE_LINE_LIMIT = 1000
MAXIMUM_RESULT_ROWS = 5000
HEARTBEAT_INTERVAL_SECONDS = 15.0
ENVIRONMENT_VARIABLE_ALLOWLIST = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTORCH_ENABLE_MPS_FALLBACK")
# Any safe folder-name shape: no slashes, no dots, so an id can never leave gui_jobs/. Generated ids are job_<16 hex>.
JOB_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
LOG_STREAM_NAMES = ("stdout", "stderr")
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled", "interrupted"})
ACTIVE_STATES = frozenset({"queued", "running"})
PATH_PARAMETER_KINDS = frozenset(
    {ParameterKind.EXISTING_PATH_IN_REPO, ParameterKind.NEW_OUTPUT_PATH_IN_BUILD, ParameterKind.RUN_DIRECTORY}
)
INTERNAL_FIELD_NAMES = frozenset({"process_group_id", "exclusive_resource", "needs_compute_slot"})
MAXIMUM_EVENTS_HELD_IN_MEMORY = 50_000
MANAGER_LOCK_FILE_NAME = "manager.lock"
PERSISTED_REQUIRED_FIELD_NAMES = frozenset(
    {"job_id", "action_id", "title", "state", "side_effect_class", "argv_display", "parameters", "created_at_utc"}
)


def utc_timestamp_text(moment: datetime | None = None) -> str:
    return (moment or datetime.now(UTC)).isoformat(timespec="milliseconds")


def _needs_compute_slot(action: ActionDefinition) -> bool:
    return action.side_effect_class is SideEffectClass.LONG_COMPUTE or action.runtime_class is RuntimeClass.LONG_RUNNING


def _elapsed_seconds(started_at_utc: str | None, finished_at_utc: str | None, now: datetime) -> float | None:
    if started_at_utc is None:
        return None
    end_moment = datetime.fromisoformat(finished_at_utc) if finished_at_utc else now
    return round((end_moment - datetime.fromisoformat(started_at_utc)).total_seconds(), 3)


@dataclass
class _JobState:
    job_id: str
    action_id: str
    title: str
    state: str
    side_effect_class: str
    argv_display: list[str]
    parameters: dict[str, Any]
    created_at_utc: str
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    exit_code: int | None = None
    last_log_line: str | None = None
    stdout_line_count: int = 0
    stderr_line_count: int = 0
    error_message: str | None = None
    result: dict[str, Any] | None = None
    rerun_of: str | None = None
    process_group_id: int | None = None
    exclusive_resource: str | None = None
    needs_compute_slot: bool = False

    def to_public_dict(self, now: datetime) -> dict[str, Any]:
        public = {name: value for name, value in asdict(self).items() if name not in INTERNAL_FIELD_NAMES}
        public["elapsed_seconds"] = _elapsed_seconds(self.started_at_utc, self.finished_at_utc, now)
        return public


@dataclass
class _JobRuntime:
    action: ActionDefinition
    process: subprocess.Popen
    absolute_parameter_values: dict[str, Any]
    mirror_handles: dict[str, BinaryIO]
    reader_threads: list[threading.Thread] = field(default_factory=list)
    cancel_requested: bool = False


@dataclass(frozen=True)
class _PendingLaunch:
    job_id: str
    action: ActionDefinition
    absolute_parameter_values: dict[str, Any]
    argv_elements: list[str]


class _JobEventLog:
    """Ordered events for one job, mirrored in events.jsonl. Only the newest events stay in memory; older ones are read
    back from disk on demand. event_id is 1-based and gap-free; line_number counts log events only."""

    def __init__(self, events_file_path: Path, maximum_events_held_in_memory: int = MAXIMUM_EVENTS_HELD_IN_MEMORY) -> None:
        if maximum_events_held_in_memory < 1:
            raise ValueError(f"maximum_events_held_in_memory must be at least 1, got {maximum_events_held_in_memory}")
        self._events_file_path = events_file_path
        self._maximum_events_held_in_memory = maximum_events_held_in_memory
        self._condition = threading.Condition()
        self._held_events: list[dict[str, Any]] = []
        self._first_held_event_id = 1
        self._total_event_count = 0
        self._log_line_count = 0
        self._terminal_event_id: int | None = None
        if events_file_path.is_file():
            with events_file_path.open(encoding="utf-8") as handle:
                for raw_line in handle:
                    if raw_line.strip():
                        self._remember_locked(json.loads(raw_line))

    def _remember_locked(self, event: dict[str, Any]) -> None:
        self._held_events.append(event)
        self._total_event_count += 1
        overflow_count = len(self._held_events) - self._maximum_events_held_in_memory
        if overflow_count > 0:
            del self._held_events[:overflow_count]
            self._first_held_event_id += overflow_count
        if event["kind"] == "log":
            self._log_line_count = event["line_number"]
        if event["kind"] == "state" and event["state"] in TERMINAL_STATES:
            self._terminal_event_id = event["event_id"]

    def _all_events_from_disk_locked(self) -> list[dict[str, Any]]:
        if not self._events_file_path.is_file():
            return []
        with self._events_file_path.open(encoding="utf-8") as handle:
            return [json.loads(raw_line) for raw_line in handle if raw_line.strip()]

    def _events_are_all_held_locked(self) -> bool:
        return self._first_held_event_id == 1

    def append_event(self, kind: str, fields: Mapping[str, Any]) -> dict[str, Any]:
        with self._condition:
            event: dict[str, Any] = {"event_id": self._total_event_count + 1, "kind": kind, **fields}
            if kind == "log":
                event["line_number"] = self._log_line_count + 1
            with self._events_file_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, allow_nan=False) + "\n")
            self._remember_locked(event)
            self._condition.notify_all()
            return event

    def events_after(self, after_event_id: int) -> list[dict[str, Any]]:
        with self._condition:
            if after_event_id >= self._total_event_count:
                return []
            if after_event_id + 1 >= self._first_held_event_id:
                return list(self._held_events[after_event_id + 1 - self._first_held_event_id:])
            return [event for event in self._all_events_from_disk_locked() if event["event_id"] > after_event_id]

    def has_terminal_event(self) -> bool:
        with self._condition:
            return self._terminal_event_id is not None

    def wait_for_events_after(self, after_event_id: int, timeout_seconds: float) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: self._total_event_count > after_event_id, timeout=timeout_seconds)

    def log_events_after(self, after_line_number: int, stream: str | None, limit: int) -> list[dict[str, Any]]:
        with self._condition:
            oldest_held_line_number = next((event["line_number"] for event in self._held_events if event["kind"] == "log"), None)
            memory_covers_request = (
                self._events_are_all_held_locked()
                or after_line_number >= self._log_line_count
                or (oldest_held_line_number is not None and after_line_number + 1 >= oldest_held_line_number)
            )
            source = self._held_events if memory_covers_request else self._all_events_from_disk_locked()
            matching = [
                event
                for event in source
                if event["kind"] == "log" and event["line_number"] > after_line_number and (stream is None or event["stream"] == stream)
            ]
            return matching[:limit]

    def text_lines_for_stream(self, stream: str) -> list[str]:
        with self._condition:
            source = self._held_events if self._events_are_all_held_locked() else self._all_events_from_disk_locked()
            return [event["text"] for event in source if event["kind"] == "log" and event["stream"] == stream]


class JobManager:
    """Runs, tracks, cancels and reconciles GUI jobs. All shared state is guarded by one re-entrant lock."""

    def __init__(
        self,
        repository_root: Path,
        registry: Mapping[str, ActionDefinition],
        sandbox: RepositorySandbox,
        maximum_compute_jobs: int = DEFAULT_MAXIMUM_COMPUTE_JOBS,
    ) -> None:
        if maximum_compute_jobs < 1:
            raise ValueError(f"maximum_compute_jobs must be at least 1, got {maximum_compute_jobs}")
        self._repository_root = Path(repository_root).resolve()
        self._jobs_directory = self._repository_root / "build" / "ffn_observatory" / "gui_jobs"
        self._registry = dict(registry)
        self._sandbox = sandbox
        self._maximum_compute_jobs = maximum_compute_jobs
        venv_interpreter = self._repository_root / ".venv" / "bin" / "python"
        self._interpreter_path = str(venv_interpreter) if venv_interpreter.is_file() else sys.executable
        self._lock = threading.RLock()
        self._runtime_finished = threading.Condition(self._lock)
        self._states: dict[str, _JobState] = {}
        self._queued_launches: list[_PendingLaunch] = []
        self._runtimes: dict[str, _JobRuntime] = {}
        self._event_logs: dict[str, _JobEventLog] = {}
        self._jobs_needing_event_rebuild: set[str] = set()
        self._lock_handle: BinaryIO | None = None
        self._owns_jobs_directory = self._acquire_jobs_directory_lock()
        self._load_persisted_jobs()

    # ----- public API -------------------------------------------------------------------------------------------

    def submit(
        self,
        action_id: str,
        raw_parameters: Mapping[str, Any] | None,
        confirmed: bool,
        rerun_of: str | None = None,
    ) -> dict[str, Any]:
        action = self._registry.get(action_id)
        if action is None:
            raise GuiRequestRejected(
                404,
                "unknown_action",
                f"There is no action named {action_id!r}. Pick an action from the Runs, Research or Setup pages.",
                parameter_name="action_id",
            )
        if rerun_of is not None:
            self._require_state(rerun_of)
        try:
            absolute_values = validate_parameter_values(action, dict(raw_parameters or {}), self._sandbox)
        except ParameterValidationError as error:
            raise GuiRequestRejected(
                400,
                "invalid_parameter",
                f"The value for {error.parameter_name!r} is not valid: {error.message}. Change it and submit again.",
                parameter_name=error.parameter_name,
            ) from error
        if action.requires_confirmation and not confirmed:
            raise GuiRequestRejected(
                409,
                "needs_confirmation",
                f"{action.title} changes files or runs for a long time. Read the statement and confirm to run it.",
                extra_fields={"confirmation_text": action.confirmation_text},
            )
        argv_elements = build_argv_list(action, absolute_values)
        with self._lock:
            if action.exclusive_resource and self._resource_is_in_use_locked(action.exclusive_resource, active_only=True):
                raise GuiRequestRejected(
                    409,
                    "resource_busy",
                    f"{action.title} needs the {action.exclusive_resource} resource, and another job is using it. "
                    "Wait for that job to finish or cancel it, then submit again.",
                )
            job_id = "job_" + secrets.token_hex(8)
            state = _JobState(
                job_id=job_id,
                action_id=action.action_id,
                title=action.title,
                state="queued",
                side_effect_class=action.side_effect_class.value,
                argv_display=[self._sandbox.display_argument_text(element) for element in [self._interpreter_path, *argv_elements]],
                parameters=self._display_parameters(action, absolute_values),
                created_at_utc=utc_timestamp_text(),
                rerun_of=rerun_of,
                exclusive_resource=action.exclusive_resource,
                needs_compute_slot=_needs_compute_slot(action),
            )
            self._states[job_id] = state
            self._job_directory(job_id).mkdir(parents=True, exist_ok=True)
            self._persist_locked(state)
            pending = _PendingLaunch(job_id, action, absolute_values, argv_elements)
            if state.needs_compute_slot and self._running_compute_count_locked() >= self._maximum_compute_jobs:
                self._queued_launches.append(pending)
                self._publish_state_locked(state)
            else:
                self._start_locked(pending)
            return state.to_public_dict(datetime.now(UTC))

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._require_state(job_id).to_public_dict(datetime.now(UTC))

    def list_jobs(self, state_filter: str | None = None, action_id_filter: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        now = datetime.now(UTC)
        with self._lock:
            matching = [
                state
                for state in self._states.values()
                if (state_filter is None or state.state == state_filter)
                and (action_id_filter is None or state.action_id == action_id_filter)
            ]
            matching.sort(key=lambda state: (state.created_at_utc, state.job_id), reverse=True)
            return [state.to_public_dict(now) for state in matching[:limit]]

    def read_log(self, job_id: str, after_line_number: int, stream: str) -> dict[str, Any]:
        if stream not in (*LOG_STREAM_NAMES, "both"):
            raise GuiRequestRejected(400, "invalid_stream", f"stream must be stdout, stderr or both, not {stream!r}.", parameter_name="stream")
        with self._lock:
            self._require_state(job_id)
            event_log = self._event_log_locked(job_id)
        events = event_log.log_events_after(after_line_number, None if stream == "both" else stream, LOG_PAGE_LINE_LIMIT)
        lines = [{"line_number": event["line_number"], "stream": event["stream"], "text": event["text"]} for event in events]
        next_after_line = lines[-1]["line_number"] if lines else after_line_number
        return {"lines": lines, "next_after_line": next_after_line}

    def subscribe(self, job_id: str, after_event_id: int = 0, heartbeat_seconds: float = HEARTBEAT_INTERVAL_SECONDS) -> Iterator[dict[str, Any]]:
        """Yield events after `after_event_id`, then heartbeats while idle. Ends after the terminal state event."""
        with self._lock:
            self._require_state(job_id)
            event_log = self._event_log_locked(job_id)
        cursor = after_event_id
        while True:
            pending_events = event_log.events_after(cursor)
            if pending_events:
                for event in pending_events:
                    cursor = event["event_id"]
                    yield event
                    if event["kind"] == "state" and event["state"] in TERMINAL_STATES:
                        return
                continue
            if event_log.has_terminal_event():
                return
            if not event_log.wait_for_events_after(cursor, heartbeat_seconds):
                yield {"kind": "heartbeat"}

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Queued jobs are cancelled at once. Running jobs get SIGTERM and SIGKILL after CANCEL_GRACE_SECONDS."""
        with self._lock:
            state = self._require_state(job_id)
            if state.state == "queued":
                self._queued_launches = [pending for pending in self._queued_launches if pending.job_id != job_id]
                state.state = "cancelled"
                state.error_message = "Cancelled by the user before it started."
                state.finished_at_utc = utc_timestamp_text()
                self._persist_locked(state)
                self._publish_state_locked(state)
            elif state.state == "running":
                runtime = self._runtimes.get(job_id)
                if runtime is None:
                    raise GuiRequestRejected(
                        409,
                        "job_owned_by_another_server",
                        "This job is running in another server process on this checkout, so this server cannot stop it. "
                        "Cancel it from that server's Jobs page, or wait for it to finish.",
                    )
                if not runtime.cancel_requested:
                    runtime.cancel_requested = True
                    self._signal_process_group(state.process_group_id, signal.SIGTERM)
                    threading.Thread(
                        target=self._escalate_to_kill_after_grace,
                        args=(runtime.process, state.process_group_id),
                        daemon=True,
                        name=f"{job_id}-kill-escalation",
                    ).start()
            return state.to_public_dict(datetime.now(UTC))

    @property
    def owns_jobs_directory(self) -> bool:
        """False when another live server process on this checkout holds the jobs-directory lock."""
        return self._owns_jobs_directory

    def close(self) -> None:
        """Release the jobs-directory lock so a later server on this checkout can take over."""
        with self._lock:
            if self._lock_handle is not None:
                self._lock_handle.close()
                self._lock_handle = None
            self._owns_jobs_directory = False

    def reconcile_on_startup(self) -> list[str]:
        """Mark queued jobs, and running jobs whose process group is gone, as interrupted. Returns their ids.

        A manager that does not own the jobs-directory lock reconciles nothing: another live server owns those jobs.
        A running job whose process group still exists belongs to a live server, so it is left alone.
        """
        interrupted_job_ids: list[str] = []
        if not self._owns_jobs_directory:
            return interrupted_job_ids
        with self._lock:
            for state in self._states.values():
                if state.state not in ACTIVE_STATES:
                    continue
                if state.state == "running" and self._process_group_exists(state.process_group_id):
                    continue
                state.state = "interrupted"
                state.finished_at_utc = utc_timestamp_text()
                state.error_message = (
                    "The server stopped before this job finished, so the GUI marked it interrupted. "
                    "Open its log for what it printed, then rerun it if you need the result."
                )
                self._persist_locked(state)
                self._publish_state_locked(state)
                interrupted_job_ids.append(state.job_id)
            self._queued_launches = []
        return interrupted_job_ids

    def shutdown(self, cancel_running: bool = True) -> None:
        """Cancel active jobs (when asked), wait for them to exit, SIGKILL any that ignored SIGTERM, release the lock."""
        if cancel_running:
            self._cancel_all_and_wait()
        self.close()

    def _cancel_all_and_wait(self) -> None:
        with self._lock:
            for job_id in [pending.job_id for pending in self._queued_launches]:
                self.cancel(job_id)
            for job_id in list(self._runtimes):
                self.cancel(job_id)
            finished_in_time = self._runtime_finished.wait_for(lambda: not self._runtimes, timeout=CANCEL_GRACE_SECONDS + 1.0)
            if not finished_in_time:
                for job_id in list(self._runtimes):
                    self._signal_process_group(self._states[job_id].process_group_id, signal.SIGKILL)
                self._runtime_finished.wait_for(lambda: not self._runtimes, timeout=CANCEL_GRACE_SECONDS)

    # ----- launching and finishing ------------------------------------------------------------------------------

    def _start_locked(self, pending: _PendingLaunch) -> None:
        state = self._states[pending.job_id]
        job_directory = self._job_directory(pending.job_id)
        mirror_handles = {
            "stdout": (job_directory / "stdout.log").open("ab"),
            "stderr": (job_directory / "stderr.log").open("ab"),
        }
        try:
            process = subprocess.Popen(
                [self._interpreter_path, *pending.argv_elements],
                cwd=self._repository_root,
                env=self._child_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                start_new_session=True,
            )
        except OSError as error:
            for handle in mirror_handles.values():
                handle.close()
            state.state = "failed"
            state.finished_at_utc = utc_timestamp_text()
            state.error_message = (
                f"The process could not start ({error}). Check that {self._interpreter_path} exists, then rerun the job."
            )
            self._persist_locked(state)
            self._publish_state_locked(state)
            return
        state.state = "running"
        state.started_at_utc = utc_timestamp_text()
        state.process_group_id = process.pid
        runtime = _JobRuntime(
            action=pending.action,
            process=process,
            absolute_parameter_values=pending.absolute_parameter_values,
            mirror_handles=mirror_handles,
        )
        self._runtimes[pending.job_id] = runtime
        for stream_name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
            reader = threading.Thread(
                target=self._pump_stream_into_log,
                args=(pending.job_id, stream_name, pipe),
                daemon=True,
                name=f"{pending.job_id}-{stream_name}",
            )
            runtime.reader_threads.append(reader)
            reader.start()
        threading.Thread(
            target=self._wait_for_process_then_finish,
            args=(pending.job_id, runtime),
            daemon=True,
            name=f"{pending.job_id}-waiter",
        ).start()
        self._persist_locked(state)
        self._publish_state_locked(state)

    def _wait_for_process_then_finish(self, job_id: str, runtime: _JobRuntime) -> None:
        exit_code = runtime.process.wait()
        for reader in runtime.reader_threads:
            reader.join()
        self._finish_job(job_id, exit_code)

    def _finish_job(self, job_id: str, exit_code: int) -> None:
        with self._lock:
            runtime = self._runtimes.pop(job_id)
            state = self._states[job_id]
            for handle in runtime.mirror_handles.values():
                handle.close()
            event_log = self._event_log_locked(job_id)
            state.exit_code = exit_code
            state.finished_at_utc = utc_timestamp_text()
            if runtime.cancel_requested:
                state.state = "cancelled"
                state.error_message = "Cancelled by the user."
            elif exit_code == 0:
                state.state = "succeeded"
                state.result = self._parse_result(runtime.action, runtime.absolute_parameter_values, event_log)
            else:
                state.state = "failed"
                state.error_message = self._failure_message(exit_code, event_log)
            self._persist_locked(state)
            self._publish_state_locked(state)
            self._runtime_finished.notify_all()
            self._start_queued_launches_locked()

    def _start_queued_launches_locked(self) -> None:
        still_waiting: list[_PendingLaunch] = []
        for pending in self._queued_launches:
            state = self._states[pending.job_id]
            compute_slots_full = state.needs_compute_slot and self._running_compute_count_locked() >= self._maximum_compute_jobs
            resource_held = bool(state.exclusive_resource) and self._resource_is_in_use_locked(state.exclusive_resource, active_only=False)
            if compute_slots_full or resource_held:
                still_waiting.append(pending)
            else:
                self._start_locked(pending)
        self._queued_launches = still_waiting

    def _pump_stream_into_log(self, job_id: str, stream_name: str, pipe: BinaryIO) -> None:
        try:
            while True:
                raw_chunk = pipe.readline(MAXIMUM_RAW_READ_CHUNK_BYTES)
                if not raw_chunk:
                    break
                self._record_log_line(job_id, stream_name, raw_chunk)
        finally:
            pipe.close()

    def _record_log_line(self, job_id: str, stream_name: str, raw_chunk: bytes) -> None:
        text = _decode_log_line(raw_chunk)
        with self._lock:
            state = self._states[job_id]
            runtime = self._runtimes[job_id]
            runtime.mirror_handles[stream_name].write((text + "\n").encode("utf-8"))
            runtime.mirror_handles[stream_name].flush()
            if stream_name == "stdout":
                state.stdout_line_count += 1
            else:
                state.stderr_line_count += 1
            state.last_log_line = text
            self._event_log_locked(job_id).append_event("log", {"stream": stream_name, "text": text})

    def _escalate_to_kill_after_grace(self, process: subprocess.Popen, process_group_id: int | None) -> None:
        try:
            process.wait(timeout=CANCEL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            self._signal_process_group(process_group_id, signal.SIGKILL)

    # ----- results ----------------------------------------------------------------------------------------------

    def _parse_result(self, action: ActionDefinition, absolute_values: Mapping[str, Any], event_log: _JobEventLog) -> dict[str, Any]:
        parsed: Any = None
        parse_error: str | None = None
        try:
            parsed = self._parse_by_strategy(action, absolute_values, event_log)
        except (OSError, ValueError, csv.Error) as error:
            parse_error = f"The result could not be read ({error}). The job log still shows the full output."
        return {
            "renderer": action.result.renderer.value,
            "parsed": parsed,
            "artifacts": self._artifacts_for_result(action, absolute_values),
            "parse_error": parse_error,
        }

    def _parse_by_strategy(self, action: ActionDefinition, absolute_values: Mapping[str, Any], event_log: _JobEventLog) -> Any:
        parser = action.result.parser
        stdout_lines = event_log.text_lines_for_stream("stdout")
        if parser is ResultParser.TEXT_LINES:
            return {"lines": stdout_lines[:MAXIMUM_RESULT_ROWS], "truncated": len(stdout_lines) > MAXIMUM_RESULT_ROWS}
        if parser is ResultParser.KEY_VALUE_LINES:
            rows = []
            for line in stdout_lines[:MAXIMUM_RESULT_ROWS]:
                fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
                rows.append({"text": line, "fields": fields})
            return {"rows": rows, "truncated": len(stdout_lines) > MAXIMUM_RESULT_ROWS}
        if parser is ResultParser.JSON_STDOUT:
            return json.loads("\n".join(stdout_lines))
        if parser is ResultParser.JSON_OUTPUT_FILE:
            return json.loads(_read_bounded_text(self._result_file_path(action, absolute_values)))
        if parser is ResultParser.CSV_OUTPUT_FILE:
            return _read_bounded_csv(self._result_file_path(action, absolute_values))
        raise ValueError(f"{action.action_id} names an unknown result parser {parser!r}")

    def _result_file_path(self, action: ActionDefinition, absolute_values: Mapping[str, Any]) -> Path:
        parameter_name = action.result.result_file_parameter_name
        if parameter_name is None or parameter_name not in absolute_values:
            raise ValueError(f"{action.action_id} did not record an output file path to read")
        return Path(absolute_values[parameter_name])

    def _artifacts_for_result(self, action: ActionDefinition, absolute_values: Mapping[str, Any]) -> list[dict[str, Any]]:
        labels_by_name = {parameter.name: parameter.label for parameter in action.parameters}
        artifacts: list[dict[str, Any]] = []
        spec = action.result
        for parameter_name, kind in ((spec.result_file_parameter_name, "file"), (spec.run_directory_parameter_name, "run_directory")):
            if parameter_name and parameter_name in absolute_values:
                artifacts.append(self._artifact_entry(labels_by_name[parameter_name], absolute_values[parameter_name], kind))
        for parameter_name in spec.download_parameter_names:
            value = absolute_values.get(parameter_name)
            values = value if isinstance(value, list) else [value] if value is not None else []
            artifacts.extend(self._artifact_entry(labels_by_name[parameter_name], item, "download") for item in values)
        return artifacts

    def _artifact_entry(self, label: str, path_text: str, kind: str) -> dict[str, Any]:
        return {"label": label, "path": self._sandbox.display_path(Path(path_text)), "kind": kind}

    def _failure_message(self, exit_code: int, event_log: _JobEventLog) -> str:
        stderr_lines = event_log.text_lines_for_stream("stderr")
        message = f"The process exited with code {exit_code}."
        if stderr_lines:
            message += f" Last error line: {stderr_lines[-1]}"
        return message + " Open the job log for the full output."

    # ----- helpers ----------------------------------------------------------------------------------------------

    def _require_state(self, job_id: str) -> _JobState:
        if not JOB_IDENTIFIER_PATTERN.fullmatch(job_id) or job_id not in self._states:
            raise GuiRequestRejected(404, "job_not_found", f"No job has the id {job_id!r}. Open the Jobs page to see the jobs that exist.")
        return self._states[job_id]

    def _job_directory(self, job_id: str) -> Path:
        return self._jobs_directory / job_id

    def _event_log_locked(self, job_id: str) -> _JobEventLog:
        if job_id not in self._event_logs:
            if job_id in self._jobs_needing_event_rebuild:
                self._jobs_needing_event_rebuild.discard(job_id)
                self._event_logs[job_id] = self._rebuild_event_log_from_mirror_files(job_id)
            else:
                self._event_logs[job_id] = _JobEventLog(self._job_directory(job_id) / "events.jsonl")
        return self._event_logs[job_id]

    def _rebuild_event_log_from_mirror_files(self, job_id: str) -> _JobEventLog:
        """A job from an older layout has job.json and stdout.log/stderr.log but no events.jsonl. Rebuild the log
        events in file order (stdout then stderr) and, for a finished job, its terminal state event."""
        job_directory = self._job_directory(job_id)
        event_log = _JobEventLog(job_directory / "events.jsonl")
        for stream_name in LOG_STREAM_NAMES:
            mirror_path = job_directory / f"{stream_name}.log"
            if not mirror_path.is_file():
                continue
            for text in _mirror_file_lines(mirror_path):
                event_log.append_event("log", {"stream": stream_name, "text": text})
        state = self._states[job_id]
        if state.state in TERMINAL_STATES:
            event_log.append_event("state", {"state": state.state, "job": state.to_public_dict(datetime.now(UTC))})
        return event_log

    def _acquire_jobs_directory_lock(self) -> bool:
        """Hold an exclusive flock on gui_jobs/manager.lock while this manager lives. False if another holds it."""
        self._jobs_directory.mkdir(parents=True, exist_ok=True)
        lock_handle = (self._jobs_directory / MANAGER_LOCK_FILE_NAME).open("ab")
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_handle.close()
            return False
        self._lock_handle = lock_handle
        return True

    def _publish_state_locked(self, state: _JobState) -> None:
        self._event_log_locked(state.job_id).append_event(
            "state",
            {"state": state.state, "job": state.to_public_dict(datetime.now(UTC))},
        )

    def _persist_locked(self, state: _JobState) -> None:
        job_directory = self._job_directory(state.job_id)
        job_directory.mkdir(parents=True, exist_ok=True)
        temporary_path = job_directory / "job.json.tmp"
        temporary_path.write_text(json.dumps(asdict(state), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary_path, job_directory / "job.json")

    def _load_persisted_jobs(self) -> None:
        if not self._jobs_directory.is_dir():
            return
        for job_directory in sorted(self._jobs_directory.iterdir()):
            job_file = job_directory / "job.json"
            if not JOB_IDENTIFIER_PATTERN.fullmatch(job_directory.name) or not job_file.is_file():
                continue
            try:
                state = _job_state_from_document(json.loads(job_file.read_text(encoding="utf-8")), job_file)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{job_file} is damaged ({error}). Delete that job folder or repair job.json, then restart the server."
                ) from error
            self._states[state.job_id] = state
            if not (job_directory / "events.jsonl").is_file():
                self._jobs_needing_event_rebuild.add(state.job_id)

    def _display_parameters(self, action: ActionDefinition, absolute_values: Mapping[str, Any]) -> dict[str, Any]:
        path_parameter_names = {parameter.name for parameter in action.parameters if parameter.kind in PATH_PARAMETER_KINDS}
        displayed: dict[str, Any] = {}
        for name, value in absolute_values.items():
            if name not in path_parameter_names:
                displayed[name] = value
            elif isinstance(value, list):
                displayed[name] = [self._sandbox.display_path(Path(item)) for item in value]
            else:
                displayed[name] = self._sandbox.display_path(Path(value))
        return displayed

    def _running_compute_count_locked(self) -> int:
        return sum(1 for job_id in self._runtimes if self._states[job_id].needs_compute_slot)

    def _resource_is_in_use_locked(self, resource_name: str, active_only: bool) -> bool:
        if active_only:
            return any(state.exclusive_resource == resource_name and state.state in ACTIVE_STATES for state in self._states.values())
        return any(self._states[job_id].exclusive_resource == resource_name for job_id in self._runtimes)

    def _child_environment(self) -> dict[str, str]:
        environment = {name: os.environ[name] for name in ENVIRONMENT_VARIABLE_ALLOWLIST if name in os.environ}
        environment["PYTHONPATH"] = str(self._repository_root)
        environment["PYTHONUNBUFFERED"] = "1"  # without this, child output reaches the live log only at exit
        return environment

    def _signal_process_group(self, process_group_id: int | None, signal_number: int) -> None:
        if process_group_id is None:
            return
        try:
            os.killpg(process_group_id, signal_number)
        except ProcessLookupError:
            # The group already exited between the check and the signal; there is nothing left to stop.
            return

    def _process_group_exists(self, process_group_id: int | None) -> bool:
        if process_group_id is None:
            return False
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True


def _job_state_from_document(document: Any, job_file: Path) -> _JobState:
    """Accept any job.json that has the persisted required fields; unknown keys (such as elapsed_seconds) are ignored."""
    if not isinstance(document, dict):
        raise TypeError(f"{job_file} must hold a JSON object. Delete that job folder or repair job.json, then restart the server.")
    missing_field_names = sorted(PERSISTED_REQUIRED_FIELD_NAMES - set(document))
    if missing_field_names:
        raise ValueError(
            f"{job_file} is missing {missing_field_names}. Delete that job folder or repair job.json, then restart the server."
        )
    known_field_names = {field_definition.name for field_definition in fields(_JobState)}
    return _JobState(**{name: value for name, value in document.items() if name in known_field_names})


def _mirror_file_lines(mirror_path: Path) -> list[str]:
    text = mirror_path.read_bytes().decode("utf-8", errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _decode_log_line(raw_chunk: bytes) -> str:
    stripped = raw_chunk.rstrip(b"\r\n")
    if len(stripped) > MAXIMUM_LOG_LINE_BYTES:
        return stripped[:MAXIMUM_LOG_LINE_BYTES].decode("utf-8", errors="replace") + LOG_LINE_TRUNCATION_MARKER
    return stripped.decode("utf-8", errors="replace")


def _read_bounded_text(path: Path) -> str:
    size_bytes = path.stat().st_size
    if size_bytes > MAXIMUM_READ_BYTES:
        raise ValueError(f"{path.name} is {size_bytes} bytes; results are read up to {MAXIMUM_READ_BYTES} bytes")
    return path.read_text(encoding="utf-8")


def _read_bounded_csv(path: Path) -> dict[str, Any]:
    text = _read_bounded_text(path)
    reader = csv.reader(text.splitlines())
    header = next(reader, [])
    rows: list[list[str]] = []
    truncated = False
    for row in reader:
        if len(rows) >= MAXIMUM_RESULT_ROWS:
            truncated = True
            break
        rows.append(row)
    return {"columns": header, "rows": rows, "truncated": truncated}
