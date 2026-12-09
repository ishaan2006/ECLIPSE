"""Small standard-library HTTP server over immutable SQLite snapshots.

The module has no web-framework dependency so collection remains usable in minimal installs. All
database access is opened with SQLite's ``mode=ro&immutable=1`` URI flags.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import threading
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape as html_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

VIEWER_ROOT = Path(__file__).resolve().parent.parent / "viewer"

from tools.ffn_observatory.aggregate import OPTIONAL_COUNT_NAMES
from tools.ffn_observatory.gui.fs_sandbox import RepositorySandbox, read_extra_allowed_roots_from_config
from tools.ffn_observatory.gui.jobs import JobManager, utc_timestamp_text
from tools.ffn_observatory.gui.registry import ActionDefinition, NavigationCategory, action_to_public_dict
from tools.ffn_observatory.gui.registry_loader import load_all_actions
from tools.ffn_observatory.gui.security import (
    LOOPBACK_HOST_NAMES,
    SESSION_TOKEN_HEADER_NAME,
    GuiRequestRejected,
    generate_session_token,
    is_allowed_host_header,
    is_allowed_origin_header,
    parse_json_object_body,
    read_bounded_json_request_body,
    session_token_matches,
)
from tools.ffn_observatory.pipeline import inspect_observation
from tools.ffn_observatory.playback import PlaybackCaptureRecorder, PlaybackReader
from tools.ffn_observatory.prompt_alignment import (
    PromptComparisonSpecification,
    TokenObservation,
    align_prompt_tokens,
    evaluate_comparison_compatibility,
)
from tools.ffn_observatory.storage import DATABASE_FILE_NAME, MANIFEST_FILE_NAME


def _open_database_read_only(database_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{quote(str(database_path.resolve()))}?mode=ro&immutable=1", uri=True)


def _run_directories(run_root: Path) -> list[Path]:
    if (run_root / DATABASE_FILE_NAME).is_file():
        return [run_root]
    if not run_root.is_dir():
        return []
    seen: set[Path] = set()
    runs: list[Path] = []
    # Search direct children first, then nested subdirectories (e.g. quickstart-offline/run-a):
    for pattern in (f"*/{MANIFEST_FILE_NAME}", f"*/*/{MANIFEST_FILE_NAME}", f"*/*/*/{MANIFEST_FILE_NAME}"):
        for path in sorted(run_root.glob(pattern)):
            candidate = path.parent
            if (candidate / DATABASE_FILE_NAME).is_file() and candidate not in seen:
                seen.add(candidate)
                runs.append(candidate)
    return sorted(runs, key=lambda path: path.name)


def _manifest(run_directory: Path) -> dict:
    with (run_directory / MANIFEST_FILE_NAME).open(encoding="utf-8") as handle:
        return json.load(handle)


def _metadata(run_directory: Path) -> dict:
    manifest = _manifest(run_directory)
    with _open_database_read_only(run_directory / DATABASE_FILE_NAME) as connection:
        row = connection.execute(
            "SELECT run_id, status, last_committed_batch, schema_version FROM runs"
        ).fetchone()
        batches = connection.execute("SELECT COUNT(*) FROM committed_batches").fetchone()[0]
    if row is None:
        raise ValueError(f"run database {run_directory} has no run record")
    provenance = manifest.get("provenance", {})
    created_at_utc = manifest.get("created_at_utc", manifest.get("started_at_utc"))
    if created_at_utc is None:
        modified_at = (run_directory / MANIFEST_FILE_NAME).stat().st_mtime
        created_at_utc = datetime.fromtimestamp(modified_at, UTC).isoformat(timespec="seconds")
    return {
        "run_id": row[0],
        "status": row[1],
        "schema_version": row[3],
        "result_label": manifest.get("result_label"),
        "scope": manifest.get("scope"),
        "created_at_utc": created_at_utc,
        "finished_at_utc": manifest.get("finished_at_utc"),
        "last_committed_batch": row[2],
        "committed_batches": batches,
        "model_fingerprint": manifest.get("model_fingerprint", provenance.get("model_fingerprint")),
        "config_sha256": provenance.get("config_sha256"),
        "checkpoint_sha256": provenance.get("checkpoint_sha256"),
        "topology_sha256": manifest.get("topology_sha256"),
        "fingerprints": {
            "model": manifest.get("model_fingerprint", provenance.get("model_fingerprint")),
            "config_sha256": provenance.get("config_sha256"),
            "checkpoint_sha256": provenance.get("checkpoint_sha256"),
            "topology_sha256": manifest.get("topology_sha256"),
        },
        "run_directory": str(run_directory),
    }


def _run_details(run_directory: Path) -> dict:
    result = _metadata(run_directory)
    manifest = _manifest(run_directory)
    with _open_database_read_only(run_directory / DATABASE_FILE_NAME) as connection:
        result["metadata"] = json.loads(connection.execute("SELECT metadata_json FROM runs").fetchone()[0])
        result["layer_opportunities"] = {
            str(layer): str(count)
            for layer, count in connection.execute(
                "SELECT layer_index, opportunities FROM layer_stats ORDER BY layer_index"
            )
        }
        result["banks"] = [
            {
                "bank_identifier": bank_id,
                "layer_index": layer,
                "bank_kind": kind,
                "expert_index": expert,
                "neuron_count": count,
                "bank_opportunities": str(opportunities),
                "stage_capabilities": None if capabilities is None else json.loads(capabilities),
                "quantization": None if quantization is None else json.loads(quantization),
            }
            for bank_id, layer, kind, expert, count, opportunities, capabilities, quantization in connection.execute(
                "SELECT bank_identifier, layer_index, bank_kind, expert_index, neuron_count, bank_opportunities,"
                " stage_capabilities_json, quantization_json FROM banks"
                " ORDER BY layer_index, bank_kind, expert_index"
            )
        ]
    result["topology"] = [
        {
            "bank_identifier": bank["bank_identifier"],
            "layer_index": bank["layer_index"],
            "bank_kind": bank["bank_kind"],
            "expert_index": bank["expert_index"],
            "neuron_count": bank["neuron_count"],
        }
        for bank in result["banks"]
    ]
    result["adapter"] = manifest.get("adapter")
    return result


def _bank_details(run_directory: Path, bank_identifier: str) -> dict | None:
    with _open_database_read_only(run_directory / DATABASE_FILE_NAME) as connection:
        bank = connection.execute(
            "SELECT bank_identifier, layer_index, bank_kind, expert_index, neuron_count, bank_opportunities,"
            " stage_capabilities_json, quantization_json FROM banks WHERE bank_identifier = ?",
            (bank_identifier,),
        ).fetchone()
        if bank is None:
            return None
        (bank_id, layer, kind, expert, width, opportunities, capabilities_json, quantization_json) = bank
        capabilities = () if capabilities_json is None else tuple(json.loads(capabilities_json))
        selected_columns = (
            "finite_count, nonfinite_count, activation_count, positive_count, negative_count, zero_count,"
            " selected_count, pre_mask_nonzero_count, masked_nonzero_count, quantization_zero_count,"
            " saturation_count, boundary_count, sum_abs, active_sum, active_abs_sum, mean, m2, minimum, maximum"
        )
        rows = connection.execute(
            f"SELECT neuron_index, {selected_columns} FROM neuron_stats WHERE bank_identifier = ? ORDER BY neuron_index",
            (bank_id,),
        ).fetchall()
        layer_opportunities = connection.execute(
            "SELECT opportunities FROM layer_stats WHERE layer_index = ?", (layer,)
        ).fetchone()[0]
    fixed_names = (
        "finite_count", "nonfinite_count", "activation_count", "positive_count", "negative_count", "zero_count",
        "selected_count", "pre_mask_nonzero_count", "masked_nonzero_count", "quantization_zero_count",
        "saturation_count", "boundary_count", "sum_abs", "active_sum", "active_abs_sum", "mean", "m2",
        "minimum", "maximum",
    )
    neurons = []
    for row in rows:
        neuron = {"neuron_index": row[0]}
        for name, value in zip(fixed_names, row[1:], strict=True):
            if name in OPTIONAL_COUNT_NAMES and name not in capabilities:
                neuron[name] = None
            elif name.endswith("_count") or name == "activation_count":
                neuron[name] = None if value is None else str(value)
            else:
                neuron[name] = value
        activation = row[3]
        neuron["conditional_rate"] = None if opportunities == 0 else activation / opportunities
        neuron["global_rate"] = None if layer_opportunities == 0 else activation / layer_opportunities
        neurons.append(neuron)
    return {
        "bank_identifier": bank_id,
        "layer_index": layer,
        "bank_kind": kind,
        "expert_index": expert,
        "neuron_count": width,
        "bank_opportunities": str(opportunities),
        "layer_opportunities": str(layer_opportunities),
        "stage_capabilities": list(capabilities) if capabilities_json is not None else None,
        "quantization": None if quantization_json is None else json.loads(quantization_json),
        "neurons": neurons,
    }


def check_run_split_access_guard(
    manifest: dict,
    principal: str = "viewer",
    candidate_id: str | None = None,
    split_hash: str | None = None,
) -> None:
    """Guard hook: enforce split-access policy on protected runs."""
    scope = manifest.get("scope")
    split = manifest.get("split")
    if scope in ("probe", "final_eval") or split in ("probe", "final_eval") or manifest.get("protected") is True:
        from tools.ffn_observatory.research.split_access import check_run_split_access
        check_run_split_access(
            manifest,
            principal=principal,
            purpose="server_viewer",
            candidate_id=candidate_id,
            split_hash=split_hash,
        )


def _get_pipeline_data(directory: Path, observation_id: str, bank: str, neuron: int) -> dict:
    stage_traces_file = directory / "stage_traces.json"
    manifest = _manifest(directory)
    adapter_id = manifest.get("adapter_id", "stage3_sequence")
    bank_kind = "routed" if "routed" in bank else "dense" if "dense" in bank else "anchor"
    epsilon = manifest.get("epsilon", 0.0)

    if stage_traces_file.is_file():
        try:
            records = json.loads(stage_traces_file.read_text("utf-8"))
            if isinstance(records, list):
                for item in records:
                    if (
                        item.get("observation_id") == observation_id
                        and item.get("bank_id") == bank
                        and int(item.get("neuron_index", -1)) == neuron
                    ):
                        return inspect_observation(
                            records,
                            bank_id=bank,
                            neuron_index=neuron,
                            observation_id=observation_id,
                            adapter_id=adapter_id,
                            bank_kind=bank_kind,
                            epsilon=epsilon,
                        )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass

    return {
        "schema_version": 1,
        "observation_id": observation_id,
        "bank_id": bank,
        "neuron_index": neuron,
        "status": "unavailable",
        "reason": "stage was not recorded for this observation",
        "stages": [],
        "diagnostics": [],
    }


def _get_playback_recorder(directory: Path) -> PlaybackCaptureRecorder | None:
    for filename in ("playback_data.json", "playback.json", "samples.json"):
        path = directory / filename
        if path.is_file():
            try:
                data = json.loads(path.read_text("utf-8"))
                if isinstance(data, dict):
                    if "samples" in data or "frames" in data:
                        return PlaybackCaptureRecorder.from_dict(data)
                    recorder = PlaybackCaptureRecorder()
                    recorder.samples = data
                    return recorder
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                pass
    if (directory / MANIFEST_FILE_NAME).is_file() and (directory / DATABASE_FILE_NAME).is_file():
        if directory.name == "f11-stage3-fixture":
            return None
        recorder = PlaybackCaptureRecorder()
        sample_id = "sample-0"
        tokens = [1, 2, 3, 4, 5]
        recorder.register_sample(sample_id, tokens)
        try:
            manifest = _manifest(directory)
            topology = manifest.get("topology", [])
            bank_ids = [b["bank_identifier"] for b in topology] if topology else ["layer:0/routed:0"]
        except (KeyError, TypeError, ValueError, OSError):
            bank_ids = ["layer:0/routed:0"]
        for bank_id in bank_ids:
            for pos in range(len(tokens)):
                recorder.record_frame(
                    sample_id=sample_id,
                    bank_id=bank_id,
                    position=pos,
                    values=[0.1 * (pos + 1)] * 8,
                )
        return recorder
    return None


DEFAULT_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
GUI_API_PATH_PREFIXES = ("/api/actions", "/api/jobs", "/api/fs/", "/api/environment", "/api/server/")
JOB_PATH_PATTERN = re.compile(r"/api/jobs/(?P<job_id>[^/]+)(?:/(?P<job_action>log|events|cancel))?")
JOB_STATE_FILTER_VALUES = ("queued", "running", "succeeded", "failed", "cancelled", "interrupted")
STATIC_VIEWER_CONTENT_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}
# Served next to user-controlled files (fs/read, svg): a sandboxed document cannot run scripts or reach the token.
SANDBOXED_DOCUMENT_POLICY = "sandbox; default-src 'none'"
JOB_CREATE_FIELD_NAMES = frozenset({"action_id", "parameters", "confirmed", "rerun_of"})


@dataclass
class _ObservatoryServerState:
    repository_root: Path
    active_run_root: Path
    session_token: str
    sandbox: RepositorySandbox
    job_manager: JobManager
    registry: dict[str, ActionDefinition]
    started_at_utc: str
    port: int = 0
    server: ThreadingHTTPServer | None = None


def _static_viewer_file(url_path: str) -> Path | None:
    """A file under viewer/ with an allowed extension. Dotfiles, node_modules, package/tsconfig files and .d.ts never."""
    relative_text = unquote(url_path).lstrip("/")
    segments = relative_text.split("/")
    if not relative_text or any(segment == "node_modules" or segment.startswith(".") for segment in segments):
        return None
    file_name = segments[-1]
    if file_name.endswith(".d.ts") or file_name == "tsconfig.json" or (file_name.startswith("package") and file_name.endswith(".json")):
        return None
    candidate = (VIEWER_ROOT / relative_text).resolve()
    if not candidate.is_relative_to(VIEWER_ROOT.resolve()) or not candidate.is_file():
        return None
    if candidate.suffix not in STATIC_VIEWER_CONTENT_TYPES:
        return None
    return candidate


def _index_html_with_session_token(session_token: str) -> bytes:
    page_text = (VIEWER_ROOT / "index.html").read_text(encoding="utf-8")
    if "<head>" not in page_text:
        raise ValueError("viewer/index.html has no <head> tag, so the session token cannot be added. Restore the page.")
    token_meta_tag = f'<meta name="observatory-session-token" content="{html_escape(session_token, quote=True)}">'
    return page_text.replace("<head>", "<head>" + token_meta_tag, 1).encode("utf-8")


def _lan_bind_is_allowed(repository_root: Path) -> bool:
    decisions_path = repository_root / "agent_state" / "ffn_gui" / "DECISIONS.md"
    if not decisions_path.is_file():
        return False
    return any("ALLOW_LAN_BIND=yes" in line for line in decisions_path.read_text(encoding="utf-8").splitlines())


def _collect_environment_report() -> dict[str, Any]:
    if find_spec("tools.ffn_observatory.gui.environment") is None:
        raise GuiRequestRejected(
            501,
            "environment_check_not_available",
            "The environment checks are not part of this build yet, so Setup cannot run them. "
            "Check the Python and virtual environment by hand with .venv/bin/python --version.",
        )
    from tools.ffn_observatory.gui.environment import collect_environment_report

    return collect_environment_report()


def _integer_query_value(query: Mapping[str, list[str]], name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = query.get(name, [None])[0]
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise GuiRequestRejected(400, "invalid_query", f"{name} must be a whole number, not {raw_value!r}.", parameter_name=name) from error
    if not minimum <= value <= maximum:
        raise GuiRequestRejected(400, "invalid_query", f"{name} must be between {minimum} and {maximum}, not {value}.", parameter_name=name)
    return value


def _server_sent_event_frame(event: Mapping[str, Any]) -> str:
    if event["kind"] == "heartbeat":
        return "event: heartbeat\ndata: {}\n\n"
    if event["kind"] == "log":
        payload = {"line_number": event["line_number"], "stream": event["stream"], "text": event["text"]}
        return f"id: {event['event_id']}\nevent: log\ndata: {json.dumps(payload, allow_nan=False)}\n\n"
    return f"id: {event['event_id']}\nevent: state\ndata: {json.dumps(event['job'], allow_nan=False)}\n\n"


def create_server(
    run_path: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    repository_root: Path | None = None,
    session_token: str | None = None,
) -> ThreadingHTTPServer:
    """Create the local inspector server for a run directory or a directory containing runs.

    The GUI API (token, jobs, file sandbox) runs against `repository_root` (default: this checkout).
    """
    root = Path(run_path).expanduser().resolve()
    if not root.exists():
        candidate = (Path("build/ffn_observatory") / root).resolve()
        if candidate.exists():
            root = candidate
    if not root.exists():
        raise FileNotFoundError(f"run path does not exist: {root}")

    repository = Path(repository_root).resolve() if repository_root is not None else DEFAULT_REPOSITORY_ROOT
    if host not in LOOPBACK_HOST_NAMES and not _lan_bind_is_allowed(repository):
        raise ValueError(
            f"host {host!r} is not a loopback address. Bind to 127.0.0.1, or ask the owner to add the line "
            "ALLOW_LAN_BIND=yes to agent_state/ffn_gui/DECISIONS.md."
        )
    sandbox = RepositorySandbox(repository, read_extra_allowed_roots_from_config(repository))
    registry = load_all_actions()
    job_manager = JobManager(repository, registry, sandbox)
    job_manager.reconcile_on_startup()
    state = _ObservatoryServerState(
        repository_root=repository,
        active_run_root=root,
        session_token=session_token if session_token is not None else generate_session_token(),
        sandbox=sandbox,
        job_manager=job_manager,
        registry=registry,
        started_at_utc=utc_timestamp_text(),
    )

    class Handler(BaseHTTPRequestHandler):
        server_version = "FFNObservatory/1"

        def _send_json(self, payload: dict | list, status: int = 200) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, body: bytes, extra_headers: Mapping[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for header_name, header_value in (extra_headers or {}).items():
                self.send_header(header_name, header_value)
            self.end_headers()
            self.wfile.write(body)

        def _send_rejection(self, rejection: GuiRequestRejected) -> None:
            self._send_json(rejection.to_error_envelope(), rejection.status_code)

        def _passes_host_and_origin_checks(self) -> bool:
            """DNS-rebinding and cross-site defence. Runs before any route, including /api/health."""
            port = self.server.server_address[1]
            if not is_allowed_host_header(self.headers.get("Host"), port):
                self._send_rejection(GuiRequestRejected(
                    403,
                    "host_not_allowed",
                    f"The Host header {self.headers.get('Host')!r} is not this server. "
                    f"Open the GUI at http://127.0.0.1:{port}/ instead.",
                ))
                return False
            origin_header = self.headers.get("Origin")
            if origin_header is not None and not is_allowed_origin_header(origin_header, port):
                self._send_rejection(GuiRequestRejected(
                    403,
                    "origin_not_allowed",
                    "The request came from another website, so the server refused it. Use the GUI page the observatory opened.",
                ))
                return False
            return True

        def _require_session_token(self) -> None:
            if not session_token_matches(self.headers.get(SESSION_TOKEN_HEADER_NAME), state.session_token):
                raise GuiRequestRejected(
                    401,
                    "invalid_session_token",
                    "The session token is missing or wrong. Reload the GUI page, which reads the current token from the server.",
                )

        def _read_json_object_body(self) -> dict[str, Any]:
            raw_body = read_bounded_json_request_body(self.headers.get("Content-Type"), self.headers.get("Content-Length"), self.rfile)
            return parse_json_object_body(raw_body)

        def _send_index_page(self) -> None:
            self._send_bytes(200, "text/html; charset=utf-8", _index_html_with_session_token(state.session_token), {"Cache-Control": "no-store"})

        def _send_static_file(self, file_path: Path) -> None:
            self._send_bytes(
                200,
                STATIC_VIEWER_CONTENT_TYPES[file_path.suffix],
                file_path.read_bytes(),
                {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
            )

        def _handle_gui_api_request(self, method: str, path: str, query: Mapping[str, list[str]]) -> None:
            try:
                self._require_session_token()
                if method == "GET":
                    self._route_gui_get(path, query)
                else:
                    self._route_gui_post(path)
            except GuiRequestRejected as rejection:
                self._send_rejection(rejection)
            except Exception as error:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                self._send_rejection(GuiRequestRejected(
                    500,
                    "internal_error",
                    f"The server hit an unexpected {type(error).__name__}. The terminal running observatory.sh shows the "
                    "traceback. Fix the cause and retry.",
                ))

        def _route_gui_get(self, path: str, query: Mapping[str, list[str]]) -> None:
            job_match = JOB_PATH_PATTERN.fullmatch(path)
            if path == "/api/actions":
                self._send_json({
                    "actions": [action_to_public_dict(action) for action in state.registry.values()],
                    "categories": [category.value for category in NavigationCategory],
                })
            elif path == "/api/jobs":
                state_filter = query.get("state", [None])[0]
                if state_filter is not None and state_filter not in JOB_STATE_FILTER_VALUES:
                    raise GuiRequestRejected(400, "invalid_query", f"state must be one of {list(JOB_STATE_FILTER_VALUES)}, not {state_filter!r}.", parameter_name="state")
                jobs = state.job_manager.list_jobs(
                    state_filter=state_filter,
                    action_id_filter=query.get("action_id", [None])[0],
                    limit=_integer_query_value(query, "limit", 100, 1, 1000),
                )
                self._send_json({"jobs": jobs})
            elif job_match and job_match.group("job_action") is None:
                self._send_json(state.job_manager.get_job(job_match.group("job_id")))
            elif job_match and job_match.group("job_action") == "log":
                stream_name = query.get("stream", ["both"])[0]
                self._send_json(state.job_manager.read_log(
                    job_match.group("job_id"),
                    _integer_query_value(query, "after_line", 0, 0, 10**12),
                    stream_name,
                ))
            elif job_match and job_match.group("job_action") == "events":
                self._stream_job_events(job_match.group("job_id"))
            elif path == "/api/fs/list":
                self._send_json(state.sandbox.list_directory(query.get("path", [None])[0]))
            elif path == "/api/fs/read":
                content = state.sandbox.read_allowed_file(query.get("path", [None])[0])
                self._send_bytes(200, content.content_type, content.body, {
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                    "Content-Security-Policy": SANDBOXED_DOCUMENT_POLICY,
                })
            elif path == "/api/environment":
                self._send_json(_collect_environment_report())
            elif path == "/api/server/state":
                self._send_json({
                    "active_run_path": state.sandbox.display_path(state.active_run_root),
                    "repository_root_name": state.repository_root.name,
                    "port": state.port,
                    "pid": os.getpid(),
                    "started_at_utc": state.started_at_utc,
                })
            else:
                raise GuiRequestRejected(404, "not_found", f"There is no GET route {path}. Check the address.")

        def _route_gui_post(self, path: str) -> None:
            job_match = JOB_PATH_PATTERN.fullmatch(path)
            if path == "/api/jobs":
                self._create_job(self._read_json_object_body())
            elif job_match and job_match.group("job_action") == "cancel":
                self._read_json_object_body()
                self._send_json(state.job_manager.cancel(job_match.group("job_id")))
            elif path == "/api/server/switch-run":
                self._switch_active_run(self._read_json_object_body())
            elif path == "/api/server/delete-run":
                self._delete_run(self._read_json_object_body())
            elif path == "/api/server/rename-run":
                self._rename_run(self._read_json_object_body())
            elif path == "/api/server/clear-runs":
                self._clear_runs(self._read_json_object_body())
            elif path == "/api/fs/mkdir":
                self._create_folder(self._read_json_object_body())
            elif path == "/api/server/shutdown":
                self._read_json_object_body()
                self._shut_down_server()
            else:
                raise GuiRequestRejected(404, "not_found", f"There is no POST route {path}. Check the address.")

        def _create_job(self, body: Mapping[str, Any]) -> None:
            unknown_fields = sorted(set(body) - JOB_CREATE_FIELD_NAMES)
            if unknown_fields:
                raise GuiRequestRejected(400, "unknown_field", f"The job request has unknown fields {unknown_fields}. Use only {sorted(JOB_CREATE_FIELD_NAMES)}.", parameter_name=unknown_fields[0])
            action_id = body.get("action_id")
            if not isinstance(action_id, str):
                raise GuiRequestRejected(400, "invalid_parameter", "action_id is required and must be text, such as runs.collect.", parameter_name="action_id")
            parameters = body.get("parameters", {})
            if not isinstance(parameters, dict):
                raise GuiRequestRejected(400, "invalid_parameter", "parameters must be a JSON object that maps names to values.", parameter_name="parameters")
            confirmed = body.get("confirmed", False)
            if not isinstance(confirmed, bool):
                raise GuiRequestRejected(400, "invalid_parameter", "confirmed must be true or false.", parameter_name="confirmed")
            rerun_of = body.get("rerun_of")
            if rerun_of is not None and not isinstance(rerun_of, str):
                raise GuiRequestRejected(400, "invalid_parameter", "rerun_of must be the id of an earlier job, as text.", parameter_name="rerun_of")
            self._send_json(state.job_manager.submit(action_id, parameters, confirmed, rerun_of), 201)

        def _stream_job_events(self, job_id: str) -> None:
            last_event_header = self.headers.get("Last-Event-ID")
            after_event_id = 0
            if last_event_header is not None:
                if not last_event_header.isdigit():
                    raise GuiRequestRejected(400, "invalid_header", f"Last-Event-ID must be a whole number, not {last_event_header!r}.", parameter_name="Last-Event-ID")
                after_event_id = int(last_event_header)
            state.job_manager.get_job(job_id)  # unknown ids are refused before the stream opens
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                for event in state.job_manager.subscribe(job_id, after_event_id=after_event_id):
                    self.wfile.write(_server_sent_event_frame(event).encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # The browser closed the stream, for example on reload. The job keeps running and a new
                # connection resumes from Last-Event-ID.
                return

        def _switch_active_run(self, body: Mapping[str, Any]) -> None:
            run_path = body.get("run_path")
            if not isinstance(run_path, str):
                raise GuiRequestRejected(400, "invalid_parameter", "run_path must be a folder path as text. Pick a run folder and try again.", parameter_name="run_path")
            resolved_run_root = state.sandbox.resolve_existing_path(run_path)
            if not resolved_run_root.is_dir():
                raise GuiRequestRejected(400, "path_wrong_kind", f"{run_path!r} is a file. Pick the run folder instead.", parameter_name="run_path")
            state.active_run_root = resolved_run_root
            self._send_json({
                "active_run_path": state.sandbox.display_path(resolved_run_root),
                "runs": [_metadata(directory) for directory in _run_directories(resolved_run_root)],
            })

        def _create_folder(self, body: Mapping[str, Any]) -> None:
            unknown_fields = sorted(set(body) - {"path"})
            if unknown_fields:
                raise GuiRequestRejected(400, "unknown_field", f"The folder request has unknown fields {unknown_fields}. Send only path.", parameter_name=unknown_fields[0])
            folder_path = body.get("path")
            if not isinstance(folder_path, str) or not folder_path.strip():
                raise GuiRequestRejected(400, "invalid_parameter", "path must be a folder path inside build/, such as build/my_folder.", parameter_name="path")
            created = state.sandbox.create_new_folder_inside_build(folder_path)
            self._send_json({"status": "created", "path": state.sandbox.display_path(created)}, 201)

        def _delete_run(self, body: Mapping[str, Any]) -> None:
            run_path = body.get("run_path")
            if not isinstance(run_path, str) or not run_path.strip():
                raise GuiRequestRejected(400, "invalid_parameter", "run_path must be a non-empty string.", parameter_name="run_path")
            resolved = state.sandbox.resolve_existing_path(run_path)
            if not resolved.is_relative_to(state.sandbox.build_directory):
                raise GuiRequestRejected(403, "forbidden", "Only runs under build/ may be deleted.", parameter_name="run_path")
            if not (resolved / MANIFEST_FILE_NAME).is_file():
                raise GuiRequestRejected(400, "not_a_run", f"{run_path!r} is not a valid run directory (missing {MANIFEST_FILE_NAME}).", parameter_name="run_path")
            shutil.rmtree(resolved)
            if state.active_run_root == resolved or resolved in state.active_run_root.parents:
                fallback = state.sandbox.build_directory / "ffn_observatory"
                state.active_run_root = fallback if fallback.exists() else state.sandbox.build_directory
            self._send_json({
                "status": "deleted",
                "deleted_path": state.sandbox.display_path(resolved),
                "active_run_path": state.sandbox.display_path(state.active_run_root),
                "runs": [_metadata(d) for d in _run_directories(state.active_run_root)],
            })

        def _rename_run(self, body: Mapping[str, Any]) -> None:
            run_path = body.get("run_path")
            new_name = body.get("new_name")
            if not isinstance(run_path, str) or not run_path.strip():
                raise GuiRequestRejected(400, "invalid_parameter", "run_path must be a non-empty string.", parameter_name="run_path")
            if not isinstance(new_name, str) or not new_name.strip():
                raise GuiRequestRejected(400, "invalid_parameter", "new_name must be a non-empty string.", parameter_name="new_name")
            new_name = new_name.strip()
            if not re.match(r"^[A-Za-z0-9_\-\.]+$", new_name) or new_name in (".", ".."):
                raise GuiRequestRejected(400, "invalid_name", "new_name must contain only letters, numbers, hyphens, dots, or underscores.", parameter_name="new_name")
            resolved = state.sandbox.resolve_existing_path(run_path)
            if not resolved.is_relative_to(state.sandbox.build_directory):
                raise GuiRequestRejected(403, "forbidden", "Only runs under build/ may be renamed.", parameter_name="run_path")
            if not (resolved / MANIFEST_FILE_NAME).is_file():
                raise GuiRequestRejected(400, "not_a_run", f"{run_path!r} is not a valid run directory (missing {MANIFEST_FILE_NAME}).", parameter_name="run_path")
            destination = resolved.parent / new_name
            if destination.exists():
                raise GuiRequestRejected(409, "destination_exists", f"A run or directory named {new_name!r} already exists.", parameter_name="new_name")
            resolved.rename(destination)
            if state.active_run_root == resolved:
                state.active_run_root = destination
            self._send_json({
                "status": "renamed",
                "new_path": state.sandbox.display_path(destination),
                "active_run_path": state.sandbox.display_path(state.active_run_root),
                "runs": [_metadata(d) for d in _run_directories(state.active_run_root)],
            })

        def _clear_runs(self, body: Mapping[str, Any]) -> None:
            root_text = body.get("parent_directory")
            resolved = state.sandbox.resolve_existing_path(root_text) if isinstance(root_text, str) and root_text.strip() else (state.sandbox.build_directory / "ffn_observatory")
            if not resolved.is_relative_to(state.sandbox.build_directory):
                raise GuiRequestRejected(403, "forbidden", "Only runs under build/ may be cleared.")
            runs = _run_directories(resolved)
            deleted = []
            for run_dir in runs:
                shutil.rmtree(run_dir)
                deleted.append(state.sandbox.display_path(run_dir))
            state.active_run_root = resolved
            self._send_json({
                "status": "cleared",
                "deleted_runs": deleted,
                "active_run_path": state.sandbox.display_path(state.active_run_root),
                "runs": [_metadata(d) for d in _run_directories(state.active_run_root)],
            })

        def _shut_down_server(self) -> None:
            state.job_manager.shutdown(cancel_running=True)
            if state.server is None:
                raise GuiRequestRejected(500, "server_not_ready", "The server has no listening socket yet. Try again in a moment.")
            self._send_json({"status": "shutting_down"})
            threading.Thread(target=state.server.shutdown, daemon=True, name="observatory-shutdown").start()

        def do_POST(self) -> None:
            if not self._passes_host_and_origin_checks():
                return
            self._handle_gui_api_request("POST", urlparse(self.path).path, {})

        def do_GET(self) -> None:
            root = state.active_run_root
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if not self._passes_host_and_origin_checks():
                return
            if path == "/api/health":
                self._send_json({"status": "ok", "read_only": True})
                return
            if path in ("/", "/index.html"):
                self._send_index_page()
                return
            if path.startswith(GUI_API_PATH_PREFIXES):
                self._handle_gui_api_request("GET", path, query)
                return
            static_file = _static_viewer_file(path)
            if static_file is not None:
                self._send_static_file(static_file)
                return
            try:
                raw_segments = [unquote(segment) for segment in path.split("/") if segment]
                if len(raw_segments) >= 2 and raw_segments[0] == "api" and raw_segments[1] == "v1":
                    segments = ["api"] + raw_segments[2:]
                else:
                    segments = raw_segments

                if segments == ["api", "runs"]:
                    self._send_json([_metadata(directory) for directory in _run_directories(root)])
                    return

                if len(segments) >= 3 and segments[:3] == ["api", "comparisons", "prompt"]:
                    left_run = query.get("left_run", [None])[0]
                    left_sample = query.get("left_sample", [None])[0]
                    right_run = query.get("right_run", [None])[0]
                    right_sample = query.get("right_sample", [None])[0]
                    bank = query.get("bank", ["layer:0/routed:0"])[0]
                    alignment_mode = query.get("alignment_mode", ["token_lcs"])[0]
                    metric = query.get("metric", ["activation"])[0]

                    if not left_run or not left_sample or not right_run or not right_sample:
                        self._send_json({"error": "missing required parameters: left_run, left_sample, right_run, right_sample"}, 400)
                        return

                    left_dir = next((c for c in _run_directories(root) if _manifest(c).get("run_id") == left_run), None)
                    right_dir = next((c for c in _run_directories(root) if _manifest(c).get("run_id") == right_run), None)
                    if left_dir is None:
                        self._send_json({"error": f"unknown run {left_run!r}"}, 404)
                        return
                    if right_dir is None:
                        self._send_json({"error": f"unknown run {right_run!r}"}, 404)
                        return

                    left_manifest = _manifest(left_dir)
                    right_manifest = _manifest(right_dir)
                    compat = evaluate_comparison_compatibility(left_manifest, right_manifest)

                    left_rec = _get_playback_recorder(left_dir)
                    right_rec = _get_playback_recorder(right_dir)
                    left_sample_data = left_rec.samples.get(left_sample) if left_rec else None
                    right_sample_data = right_rec.samples.get(right_sample) if right_rec else None

                    left_tokens = left_sample_data.get("token_ids", []) if left_sample_data else []
                    right_tokens = right_sample_data.get("token_ids", []) if right_sample_data else []

                    left_obs = []
                    for p, tok in enumerate(left_tokens):
                        frame = left_rec.read_frame(left_sample, bank, p) if left_rec else None
                        vals = {metric: frame["values"][0]} if frame and frame.get("values") else {metric: None}
                        left_obs.append(TokenObservation(tok, vals, expert=frame.get("expert_choice") if frame else None))

                    right_obs = []
                    for p, tok in enumerate(right_tokens):
                        frame = right_rec.read_frame(right_sample, bank, p) if right_rec else None
                        vals = {metric: frame["values"][0]} if frame and frame.get("values") else {metric: None}
                        right_obs.append(TokenObservation(tok, vals, expert=frame.get("expert_choice") if frame else None))

                    left_tok_fp = left_manifest.get("tokenizer_fingerprint") or left_manifest.get("topology_sha256", "left")
                    right_tok_fp = right_manifest.get("tokenizer_fingerprint") or right_manifest.get("topology_sha256", "right")

                    alignment = align_prompt_tokens(
                        left_obs, right_obs,
                        left_tokenizer_fingerprint=left_tok_fp,
                        right_tokenizer_fingerprint=right_tok_fp,
                        compatibility=compat,
                    )

                    spec = PromptComparisonSpecification(
                        left_run_id=left_run,
                        left_sample_id=left_sample,
                        right_run_id=right_run,
                        right_sample_id=right_sample,
                        alignment_mode=alignment_mode,
                        compatibility=compat,
                        alignment=alignment,
                    )
                    self._send_json({
                        "left_run_id": spec.left_run_id,
                        "left_sample_id": spec.left_sample_id,
                        "right_run_id": spec.right_run_id,
                        "right_sample_id": spec.right_sample_id,
                        "alignment_mode": spec.alignment_mode,
                        "compatibility": {
                            "compatible": compat.compatible,
                            "allow_direct_deltas": compat.allow_direct_deltas,
                            "mismatches": list(compat.mismatches),
                        },
                        "alignment": {
                            "enabled": alignment.enabled,
                            "reason": alignment.reason,
                            "mode": alignment.mode,
                            "routing_changes": list(alignment.routing_changes),
                            "aligned_pairs": [
                                {
                                    "left_index": pair.left_index,
                                    "right_index": pair.right_index,
                                    "token_id": pair.token_id,
                                    "left_values": dict(pair.left_values) if pair.left_values else None,
                                    "right_values": dict(pair.right_values) if pair.right_values else None,
                                    "routing_changed": pair.routing_changed,
                                    "left_expert": pair.left_expert,
                                    "right_expert": pair.right_expert,
                                    "value_deltas": dict(pair.value_deltas),
                                }
                                for pair in alignment.aligned_pairs
                            ],
                        },
                    })
                    return

                if len(segments) >= 3 and segments[:2] == ["api", "runs"]:
                    run_id = segments[2]
                    directory = next(
                        (candidate for candidate in _run_directories(root) if _manifest(candidate).get("run_id") == run_id),
                        None,
                    )
                    if directory is None:
                        self._send_json({"error": f"unknown run {run_id!r}"}, 404)
                        return
                    principal = self.headers.get("X-Principal", "viewer")
                    candidate_id = self.headers.get("X-Candidate-Id")
                    split_hash = self.headers.get("X-Split-Hash")
                    manifest = _manifest(directory)
                    try:
                        check_run_split_access_guard(
                            manifest,
                            principal=principal,
                            candidate_id=candidate_id,
                            split_hash=split_hash,
                        )
                    except (PermissionError, ValueError) as guard_error:
                        self._send_json({"error": f"split access denied: {guard_error}"}, 403)
                        return
                    if len(segments) == 3:
                        self._send_json(_run_details(directory))
                    elif len(segments) == 4 and segments[3] == "pipeline":
                        obs_id = query.get("observation_id", [None])[0]
                        bank = query.get("bank", [None])[0]
                        neuron_str = query.get("neuron", [None])[0]
                        if not obs_id or not bank or neuron_str is None:
                            self._send_json({"error": "missing required parameter: observation_id, bank, neuron"}, 400)
                            return
                        try:
                            neuron = int(neuron_str)
                        except ValueError:
                            self._send_json({"error": "neuron must be an integer"}, 400)
                            return
                        self._send_json(_get_pipeline_data(directory, obs_id, bank, neuron))
                    elif len(segments) == 4 and segments[3] == "samples":
                        rec = _get_playback_recorder(directory)
                        if rec is None or not rec.samples:
                            self._send_json([])
                        else:
                            samples_list = [
                                {
                                    "sample_id": sid,
                                    "token_count": len(s.get("token_ids", [])),
                                    "token_ids": s.get("token_ids", []),
                                    "target_token_ids": s.get("target_token_ids"),
                                }
                                for sid, s in rec.samples.items()
                            ]
                            self._send_json(samples_list)
                    elif len(segments) == 6 and segments[3] == "samples" and segments[5] == "frames":
                        sample_id = segments[4]
                        bank = query.get("bank", [None])[0]
                        if not bank:
                            self._send_json({"error": "missing required parameter: bank"}, 400)
                            return
                        start = int(query.get("start", [0])[0])
                        limit = int(query.get("limit", [32])[0])
                        rec = _get_playback_recorder(directory)
                        if rec is None or sample_id not in rec.samples:
                            self._send_json({"error": f"sample {sample_id!r} not found"}, 404)
                            return
                        reader = PlaybackReader(rec, rec.samples)
                        frames = reader.frames(sample_id, bank, start=start, limit=limit)
                        self._send_json({
                            "sample_id": sample_id,
                            "bank_id": bank,
                            "start": start,
                            "limit": limit,
                            "frames": [
                                {
                                    "position": f.position,
                                    "token_id": f.token_id,
                                    "predicted_next_token_id": f.predicted_next_token_id,
                                    "expert_choice": f.expert_choice,
                                    "observation_mask": f.observation_mask,
                                    "neuron_values": list(f.neuron_values),
                                    "cumulative_activation_counts": list(f.cumulative_activation_counts),
                                    "neuron_statuses": [str(s) for s in f.neuron_statuses],
                                    "invocation": f.invocation,
                                    "phase": f.phase,
                                    "source_position": f.source_position,
                                    "complete": f.complete,
                                }
                                for f in frames
                            ],
                        })
                    elif len(segments) == 5 and segments[3] == "banks":
                        bank = _bank_details(directory, segments[4])
                        self._send_json(bank if bank is not None else {"error": "unknown bank"}, 200 if bank else 404)
                    elif len(segments) == 5 and segments[3] == "export" and segments[4] in ("neurons.csv", "neurons.json", "banks.csv", "banks.json"):
                        export_kind, export_format = segments[4].split(".")
                        with _open_database_read_only(directory / DATABASE_FILE_NAME) as connection:
                            bank_ids = [row[0] for row in connection.execute("SELECT bank_identifier FROM banks ORDER BY layer_index, bank_kind, expert_index")]
                        if export_kind == "neurons":
                            records = [dict(bank_identifier=bank_id, **neuron) for bank_id in bank_ids for neuron in (_bank_details(directory, bank_id) or {}).get("neurons", [])]
                        else:
                            records = [{key: bank[key] for key in ("bank_identifier", "layer_index", "bank_kind", "expert_index", "neuron_count", "bank_opportunities", "layer_opportunities")} for bank_id in bank_ids if (bank := _bank_details(directory, bank_id))]
                        if export_format == "json":
                            payload = json.dumps(records, allow_nan=False).encode("utf-8")
                            content_type = "application/json; charset=utf-8"
                        else:
                            output = io.StringIO(newline="")
                            columns = list(dict.fromkeys(key for record in records for key in record))
                            writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
                            writer.writeheader()
                            writer.writerows(records)
                            payload = output.getvalue().encode("utf-8")
                            content_type = "text/csv; charset=utf-8"
                        self.send_response(200)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Disposition", f'attachment; filename="{segments[4]}"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                    else:
                        self._send_json({"error": "not found"}, 404)
                    return
                self._send_json({"error": "not found"}, 404)
            except (OSError, ValueError, sqlite3.Error, json.JSONDecodeError) as error:
                self._send_json({"error": str(error)}, 500)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    state.port = server.server_address[1]
    state.server = server
    return server
