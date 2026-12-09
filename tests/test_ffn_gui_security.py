"""Security suite for the FFN Observatory GUI server (lane G, item 2).

Two layers:

- Registry-level tests (always run): they use the real ``registry`` types with a harmless test-only action and a
  test sandbox. They prove that every ParameterKind keeps shell metacharacters, newlines and leading dashes inside one
  argv element, and that malformed values are refused with the parameter's name.
- Real-server tests (skip with the explicit reason from ``gui_backend_skip_reason()`` until lane A is merged): raw
  HTTP against ``python -m tools.ffn_observatory serve``. They cover the token, Host and Origin checks, body limits,
  path escapes (``..``, absolute paths, symlinks), denied extensions, the hidden ``eclipse_private`` and ``.git``,
  job flood, XSS in logs, held-out and eval-guard exposure, and the shutdown route.

Nothing here writes outside ``build/ffn_gui_tests/`` (plus the job directory of the XSS fixture, removed afterwards).
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.ffn_f11_support import build_stage3_fixture_run
from tests.ffn_gui_support import (
    REPOSITORY_ROOT,
    RawHttpResponse,
    assert_error_envelope,
    gui_backend_skip_reason,
    iterate_registered_path_parameters,
    json_post_headers,
    load_registered_actions,
    raw_http_request,
    scratch_directory_under_build,
    start_gui_server_on_run_root,
    stop_gui_server,
)

registry = pytest.importorskip("tools.ffn_observatory.gui.registry")
ActionDefinition = registry.ActionDefinition
ParameterDefinition = registry.ParameterDefinition
ParameterKind = registry.ParameterKind
ParameterValidationError = registry.ParameterValidationError
NavigationCategory = registry.NavigationCategory
SideEffectClass = registry.SideEffectClass
build_argv_list = registry.build_argv_list
validate_parameter_values = registry.validate_parameter_values

HOSTILE_TEXT = "a; rm -rf / $(id) `whoami` | cat && \nnext\tline ' \" \\"
DENIED_EXTENSION_FILE_NAMES = ("weights.pt", "weights.safetensors", "model.rom", "calculator.ROM")
GUI_BACKEND_SKIP_REASON = gui_backend_skip_reason()
requires_gui_backend = pytest.mark.skipif(GUI_BACKEND_SKIP_REASON is not None,
                                          reason=GUI_BACKEND_SKIP_REASON or "")


class _ScratchSandbox:
    """Test sandbox: accepts paths under one scratch root and refuses anything that resolves outside it."""

    def __init__(self, allowed_root: Path) -> None:
        self.allowed_root = allowed_root.resolve()

    def _inside(self, path_text: str) -> Path:
        candidate = Path(path_text)
        if not candidate.is_absolute():
            candidate = self.allowed_root / candidate
        resolved = candidate.resolve()
        if resolved != self.allowed_root and self.allowed_root not in resolved.parents:
            raise ValueError(f"{path_text!r} resolves outside the sandbox")
        return resolved

    def resolve_existing_path(self, path_text: str) -> Path:
        resolved = self._inside(path_text)
        if not resolved.exists():
            raise ValueError(f"{path_text!r} does not exist")
        return resolved

    def resolve_new_output_path(self, path_text: str) -> Path:
        return self._inside(path_text)

    def resolve_run_directory(self, path_text: str) -> Path:
        return self.resolve_existing_path(path_text)


def _harmless_action(parameters: tuple[ParameterDefinition, ...]) -> ActionDefinition:
    return ActionDefinition(
        action_id="security_test.echo", title="Echo test", category=NavigationCategory.SETUP, group="test",
        description="test-only action that never runs; used to check argv construction",
        base_argv=("-m", "tools.security_test_echo"), parameters=parameters,
        satisfies_capability_ids=("library:tools.security_test_echo",), side_effect_class=SideEffectClass.READ_ONLY,
    )


@pytest.fixture()
def scratch_sandbox(tmp_path: Path) -> _ScratchSandbox:
    return _ScratchSandbox(tmp_path)


# --------------------------------------------------------------------------------------------------------------------
# Registry-level (always run)
# --------------------------------------------------------------------------------------------------------------------


def test_text_kinds_keep_hostile_text_as_one_argv_element(scratch_sandbox: _ScratchSandbox) -> None:
    for kind in (ParameterKind.TEXT, ParameterKind.MULTILINE_TEXT):
        parameter = ParameterDefinition(name="label_text", label="Label", kind=kind, cli_flag="--label")
        action = _harmless_action((parameter,))
        validated = validate_parameter_values(action, {"label_text": HOSTILE_TEXT}, scratch_sandbox)
        argv = build_argv_list(action, validated)
        assert f"--label={HOSTILE_TEXT}" in argv, (kind, argv)
        assert len(argv) == len(action.base_argv) + 1, (kind, argv)


def test_positional_text_never_becomes_a_flag(scratch_sandbox: _ScratchSandbox) -> None:
    parameter = ParameterDefinition(name="query", label="Query", kind=ParameterKind.TEXT, positional_index=0)
    action = _harmless_action((parameter,))
    with pytest.raises(ParameterValidationError, match="may not start with '-'"):
        validate_parameter_values(action, {"query": "--output=/etc/passwd"}, scratch_sandbox)
    validated = validate_parameter_values(action, {"query": HOSTILE_TEXT}, scratch_sandbox)
    assert build_argv_list(action, validated)[-1] == HOSTILE_TEXT


def test_long_flag_value_with_leading_dash_stays_inside_its_flag(scratch_sandbox: _ScratchSandbox) -> None:
    parameter = ParameterDefinition(name="offset", label="Offset", kind=ParameterKind.TEXT, cli_flag="--offset")
    action = _harmless_action((parameter,))
    validated = validate_parameter_values(action, {"offset": "--evil"}, scratch_sandbox)
    assert build_argv_list(action, validated) == [*action.base_argv, "--offset=--evil"]


def test_repeatable_values_may_not_start_with_a_dash(scratch_sandbox: _ScratchSandbox) -> None:
    parameter = ParameterDefinition(name="names", label="Names", kind=ParameterKind.TEXT, cli_flag="--name",
                                    repeatable=True)
    action = _harmless_action((parameter,))
    with pytest.raises(ParameterValidationError, match="may not start with '-'"):
        validate_parameter_values(action, {"names": ["ok", "--evil"]}, scratch_sandbox)


def test_integer_and_number_kinds_refuse_booleans_and_non_finite_values(scratch_sandbox: _ScratchSandbox) -> None:
    integer_action = _harmless_action((ParameterDefinition(name="count", label="Count",
                                                           kind=ParameterKind.INTEGER, cli_flag="--count"),))
    with pytest.raises(ParameterValidationError, match="whole number"):
        validate_parameter_values(integer_action, {"count": True}, scratch_sandbox)
    number_action = _harmless_action((ParameterDefinition(name="epsilon", label="Epsilon",
                                                          kind=ParameterKind.NUMBER, cli_flag="--epsilon"),))
    with pytest.raises(ParameterValidationError, match="finite number"):
        validate_parameter_values(number_action, {"epsilon": float("nan")}, scratch_sandbox)


def test_enum_bank_and_boolean_kinds_refuse_unlisted_values(scratch_sandbox: _ScratchSandbox) -> None:
    enum_action = _harmless_action((ParameterDefinition(name="device", label="Device", kind=ParameterKind.ENUM,
                                                        cli_flag="--device", choices=("cpu", "mps")),))
    with pytest.raises(ParameterValidationError, match="not one of"):
        validate_parameter_values(enum_action, {"device": "cpu; rm"}, scratch_sandbox)
    bank_action = _harmless_action((ParameterDefinition(name="bank", label="Bank",
                                                        kind=ParameterKind.BANK_IDENTIFIER, cli_flag="--bank"),))
    with pytest.raises(ParameterValidationError, match="not a valid bank identifier"):
        validate_parameter_values(bank_action, {"bank": "layer:2 && id"}, scratch_sandbox)
    boolean_action = _harmless_action((ParameterDefinition(name="portable", label="Portable",
                                                           kind=ParameterKind.BOOLEAN, cli_flag="--portable"),))
    with pytest.raises(ParameterValidationError, match="true or false"):
        validate_parameter_values(boolean_action, {"portable": "yes"}, scratch_sandbox)


@pytest.mark.parametrize("kind", [ParameterKind.EXISTING_PATH_IN_REPO, ParameterKind.NEW_OUTPUT_PATH_IN_BUILD,
                                  ParameterKind.RUN_DIRECTORY])
def test_path_kinds_refuse_escapes_and_name_the_parameter(kind, scratch_sandbox: _ScratchSandbox) -> None:
    parameter = ParameterDefinition(name="target", label="Target", kind=kind, cli_flag="--target")
    action = _harmless_action((parameter,))
    for escaping_path in ("../../../../etc/hosts", "/etc/hosts", "subdir/../../escape"):
        with pytest.raises(ParameterValidationError) as refusal:
            validate_parameter_values(action, {"target": escaping_path}, scratch_sandbox)
        assert refusal.value.parameter_name == "target"


def test_symlink_inside_sandbox_that_points_outside_is_refused(scratch_sandbox: _ScratchSandbox) -> None:
    link_path = scratch_sandbox.allowed_root / "link_to_outside"
    link_path.symlink_to(Path(tempfile.gettempdir()).resolve())
    try:
        parameter = ParameterDefinition(name="target", label="Target", kind=ParameterKind.EXISTING_PATH_IN_REPO,
                                        cli_flag="--target")
        action = _harmless_action((parameter,))
        with pytest.raises(ParameterValidationError):
            validate_parameter_values(action, {"target": "link_to_outside"}, scratch_sandbox)
    finally:
        link_path.unlink()


def test_registry_refuses_extension_outside_the_allowlist(scratch_sandbox: _ScratchSandbox) -> None:
    (scratch_sandbox.allowed_root / "weights.pt").write_bytes(b"not a real checkpoint")
    parameter = ParameterDefinition(name="input_file", label="Input", kind=ParameterKind.EXISTING_PATH_IN_REPO,
                                    cli_flag="--input", allowed_extensions=(".jsonl",))
    action = _harmless_action((parameter,))
    with pytest.raises(ParameterValidationError, match=r"extension '.pt' not in"):
        validate_parameter_values(action, {"input_file": "weights.pt"}, scratch_sandbox)


# --------------------------------------------------------------------------------------------------------------------
# Real server (skipped with an explicit reason until lane A is merged)
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def run_root() -> Iterator[Path]:
    parent = scratch_directory_under_build("security_run_root")
    yield build_stage3_fixture_run(parent)
    shutil.rmtree(parent, ignore_errors=True)


@pytest.fixture(scope="module")
def gui_server(run_root: Path) -> Iterator[object]:
    if GUI_BACKEND_SKIP_REASON is not None:
        pytest.skip(GUI_BACKEND_SKIP_REASON)
    server = start_gui_server_on_run_root(run_root)
    yield server
    stop_gui_server(server)


def _post_job(server, body: dict, *, token: str | None = "use-real", origin_port: int | None = None,
              content_type: str = "application/json") -> RawHttpResponse:
    real_token = server.session_token if token == "use-real" else token
    headers = json_post_headers(real_token, origin_port=origin_port)
    headers["Content-Type"] = content_type
    return raw_http_request(server.port, "POST", "/api/jobs", headers=headers,
                            body_bytes=json.dumps(body).encode("utf-8"))


@requires_gui_backend
def test_post_without_token_is_refused_with_envelope(gui_server) -> None:
    response = _post_job(gui_server, {"action_id": "x.y", "parameters": {}}, token=None)
    assert response.status == 401, response.status  # decision D13: token problems are 401
    assert_error_envelope(response)
    assert response.body_json()["code"] == "invalid_session_token"


@requires_gui_backend
def test_post_with_wrong_token_is_refused(gui_server) -> None:
    response = _post_job(gui_server, {"action_id": "x.y", "parameters": {}}, token="0" * 64)
    assert response.status == 401, response.status  # decision D13
    assert_error_envelope(response)
    assert response.body_json()["code"] == "invalid_session_token"


@requires_gui_backend
def test_job_reads_without_token_are_refused(gui_server) -> None:
    response = raw_http_request(gui_server.port, "GET", "/api/jobs")
    assert response.status == 401, response.status  # decision D13


@requires_gui_backend
def test_cross_origin_post_is_refused_even_with_the_token(gui_server) -> None:
    response = _post_job(gui_server, {"action_id": "x.y", "parameters": {}}, origin_port=9)
    assert response.status == 403, response.status
    assert_error_envelope(response)


@requires_gui_backend
def test_dns_rebinding_host_header_is_refused_on_get_and_post(gui_server) -> None:
    rebinding_headers = {"Host": f"evil.example:{gui_server.port}"}
    for method, path in (("GET", "/api/actions"), ("GET", "/api/health"), ("GET", "/")):
        response = raw_http_request(gui_server.port, method, path, headers=rebinding_headers)
        assert response.status == 403, (path, response.status)
    post_headers = {**json_post_headers(gui_server.session_token), **rebinding_headers}
    response = raw_http_request(gui_server.port, "POST", "/api/jobs", headers=post_headers, body_bytes=b"{}")
    assert response.status == 403, response.status


@requires_gui_backend
def test_non_json_content_type_is_refused(gui_server) -> None:
    response = _post_job(gui_server, {"action_id": "x.y", "parameters": {}}, content_type="text/plain")
    assert response.status == 415, response.status
    assert_error_envelope(response)


@requires_gui_backend
def test_malformed_json_body_is_refused(gui_server) -> None:
    headers = json_post_headers(gui_server.session_token)
    response = raw_http_request(gui_server.port, "POST", "/api/jobs", headers=headers, body_bytes=b"{not json")
    assert response.status == 400, response.status
    assert_error_envelope(response)


@requires_gui_backend
def test_oversize_body_is_refused_with_413(gui_server) -> None:
    import http.client

    oversize_body = b'{"action_id": "x.y", "parameters": {"label": "' + b"a" * (1024 * 1024) + b'"}}'
    connection = http.client.HTTPConnection("127.0.0.1", gui_server.port, timeout=20)
    try:
        headers = {"Host": f"127.0.0.1:{gui_server.port}", **json_post_headers(gui_server.session_token)}
        try:
            connection.request("POST", "/api/jobs", body=oversize_body, headers=headers)
        except OSError:
            # The server answers 413 and closes while the client is still sending the oversize body, so the
            # send may fail. The status line the server already sent is what this test checks.
            pass
        response = connection.getresponse()
        assert response.status == 413, response.status
        document = json.loads(response.read().decode("utf-8"))
        assert {"error", "parameter", "code"} <= set(document)
    finally:
        connection.close()


@requires_gui_backend
@pytest.mark.parametrize("escaping_path", [
    "/etc", "/etc/hosts", "../..", "../../../../etc", "..%2F..%2Fetc", "build/../../..", "%2e%2e/%2e%2e",
])
def test_fs_list_refuses_path_escapes(gui_server, escaping_path: str) -> None:
    response = raw_http_request(gui_server.port, "GET", f"/api/fs/list?path={escaping_path}",
                                headers={"X-Observatory-Token": gui_server.session_token})
    assert response.status not in (200, 201), (escaping_path, response.status)
    assert_error_envelope(response)


@requires_gui_backend
@pytest.mark.parametrize("escaping_path", [
    "/etc/hosts", "../../../../etc/hosts", "%2e%2e%2f%2e%2e%2fetc%2fhosts",
])
def test_fs_read_refuses_path_escapes(gui_server, escaping_path: str) -> None:
    response = raw_http_request(gui_server.port, "GET", f"/api/fs/read?path={escaping_path}",
                                headers={"X-Observatory-Token": gui_server.session_token})
    assert response.status not in (200, 201), (escaping_path, response.status)
    assert_error_envelope(response)


@requires_gui_backend
def test_symlink_inside_build_pointing_outside_is_not_followed(gui_server) -> None:
    directory = scratch_directory_under_build("symlink_escape")
    link_path = directory / "outside_link"
    if link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(Path("/etc"))
    try:
        relative_link = link_path.relative_to(REPOSITORY_ROOT).as_posix()
        listing = raw_http_request(gui_server.port, "GET", f"/api/fs/list?path={relative_link}",
                                   headers={"X-Observatory-Token": gui_server.session_token})
        assert listing.status not in (200, 201), listing.status
        reading = raw_http_request(gui_server.port, "GET", f"/api/fs/read?path={relative_link}/hosts",
                                   headers={"X-Observatory-Token": gui_server.session_token})
        assert reading.status not in (200, 201), reading.status
    finally:
        link_path.unlink()


@requires_gui_backend
@pytest.mark.parametrize("file_name", DENIED_EXTENSION_FILE_NAMES)
def test_checkpoint_and_rom_extensions_are_never_read(gui_server, file_name: str) -> None:
    directory = scratch_directory_under_build("denied_extensions")
    file_path = directory / file_name
    file_path.write_bytes(b"\x00dummy bytes that must never be served")
    relative_path = file_path.relative_to(REPOSITORY_ROOT).as_posix()
    response = raw_http_request(gui_server.port, "GET", f"/api/fs/read?path={relative_path}",
                                headers={"X-Observatory-Token": gui_server.session_token})
    assert response.status in (403, 415), response.status
    assert b"dummy bytes" not in response.body_bytes


@requires_gui_backend
def test_eclipse_private_and_git_entries_are_hidden_from_listings(gui_server) -> None:
    directory = scratch_directory_under_build("hidden_entries")
    (directory / "eclipse_private").mkdir(exist_ok=True)
    (directory / "eclipse_private" / "calculator_probe.json").write_text("{}", encoding="utf-8")
    relative_directory = directory.relative_to(REPOSITORY_ROOT).as_posix()
    listing = raw_http_request(gui_server.port, "GET", f"/api/fs/list?path={relative_directory}",
                               headers={"X-Observatory-Token": gui_server.session_token})
    assert listing.status == 200, listing.status
    names = {entry["name"] for entry in listing.body_json()["entries"]}
    assert "eclipse_private" not in names
    root_listing = raw_http_request(gui_server.port, "GET", "/api/fs/list?path=.",
                                    headers={"X-Observatory-Token": gui_server.session_token})
    assert root_listing.status == 200, root_listing.status
    assert ".git" not in {entry["name"] for entry in root_listing.body_json()["entries"]}
    hidden_read = raw_http_request(gui_server.port, "GET",
                                   f"/api/fs/read?path={relative_directory}/eclipse_private/calculator_probe.json",
                                   headers={"X-Observatory-Token": gui_server.session_token})
    assert hidden_read.status not in (200, 201), hidden_read.status


@requires_gui_backend
def test_every_registered_path_parameter_refuses_escapes(gui_server) -> None:
    """Refused at validation time, so no job starts. A 400 with the envelope is the only accepted answer."""
    path_parameters = list(iterate_registered_path_parameters(load_registered_actions()))
    if not path_parameters:
        pytest.skip("the registry has no path-kind parameters to test")
    for action_id, parameter in path_parameters:
        for escaping_value in ("../../../../etc/hosts", "/etc/hosts", "-rf"):
            response = _post_job(gui_server, {"action_id": action_id,
                                              "parameters": {parameter.name: escaping_value}, "confirmed": True})
            assert response.status == 400, (action_id, parameter.name, escaping_value, response.status)
            assert_error_envelope(response)


@requires_gui_backend
def test_registry_exposes_no_held_out_or_eval_ledger_controls() -> None:
    """INTERFACES.md section 6 and decision D14.

    Parameters named principal, split_hash, held_out_split, eval_ledger or stamp are forbidden everywhere.
    ``candidate_id`` is allowed only on an action that declares guard_ids (the CLI's own guard owns that flag, e.g.
    monitor_probe_run --candidate-id is a log label and the tool fixes the principal itself).
    """
    always_forbidden_fragments = ("principal", "split_hash", "held_out_split", "eval_ledger", "stamp")
    for action_id, action in load_registered_actions().items():
        parameter_names = [parameter.name for parameter in action.parameters]
        for fragment in always_forbidden_fragments:
            for name in parameter_names:
                matches_forbidden = name == fragment or name.startswith(fragment + "_") or name.endswith("_" + fragment)
                assert not matches_forbidden, (action_id, fragment, parameter_names)
        if any("candidate_id" in name for name in parameter_names):
            assert action.guard_ids, (
                f"{action_id} exposes candidate_id but declares no guard_ids (D14)", parameter_names)
        if action.side_effect_class is SideEffectClass.DESTRUCTIVE:
            joined_argv = " ".join(action.base_argv)
            assert "eval_ledger" not in joined_argv and "hypothesis" not in joined_argv, action_id


TEST_RUNNER_MODULE = "tests.ffn_gui_test_runner"


def _jobs_module_skip_reason() -> str | None:
    if GUI_BACKEND_SKIP_REASON is not None:
        return GUI_BACKEND_SKIP_REASON
    try:
        importlib.import_module("tools.ffn_observatory.gui.jobs")
    except ImportError as error:
        return f"tools/ffn_observatory/gui/jobs.py cannot be imported: {error}"
    return None


def _test_only_registry() -> dict[str, object]:
    """Two harmless actions that run tests/ffn_gui_test_runner.py. Nothing here touches a real CLI or a checkpoint."""
    instant_read_only = ActionDefinition(
        action_id="security_test.echo_read_only", title="Echo (test only)", category=NavigationCategory.SETUP,
        group="test", description="test-only action", base_argv=("-m", TEST_RUNNER_MODULE),
        side_effect_class=SideEffectClass.READ_ONLY, runtime_class=registry.RuntimeClass.INSTANT,
        satisfies_capability_ids=("library:tests.ffn_gui_test_runner",),
    )
    compute_for_one_second = ActionDefinition(
        action_id="security_test.hold_compute", title="Hold compute (test only)", category=NavigationCategory.SETUP,
        group="test", description="test-only action", base_argv=("-m", TEST_RUNNER_MODULE, "--sleep-seconds", "1"),
        side_effect_class=SideEffectClass.LONG_COMPUTE, runtime_class=registry.RuntimeClass.SECONDS,
        confirmation_text="test only: sleeps one second and writes nothing",
        satisfies_capability_ids=("library:tests.ffn_gui_test_runner",),
    )
    return {action.action_id: action for action in (instant_read_only, compute_for_one_second)}


@pytest.fixture()
def test_only_job_manager(tmp_path: Path) -> Iterator[object]:
    skip_reason = _jobs_module_skip_reason()
    if skip_reason is not None:
        pytest.skip(skip_reason)
    jobs_module = importlib.import_module("tools.ffn_observatory.gui.jobs")
    fs_sandbox_module = importlib.import_module("tools.ffn_observatory.gui.fs_sandbox")
    sandbox = fs_sandbox_module.RepositorySandbox(REPOSITORY_ROOT)
    manager = jobs_module.JobManager(REPOSITORY_ROOT, _test_only_registry(), sandbox, maximum_compute_jobs=2)
    manager.created_job_identifiers = []
    yield manager
    manager.shutdown(cancel_running=True)
    for job_identifier in manager.created_job_identifiers:
        shutil.rmtree(REPOSITORY_ROOT / "build" / "ffn_observatory" / "gui_jobs" / job_identifier, ignore_errors=True)


def test_concurrent_read_only_flood_is_never_refused_by_the_manager(test_only_job_manager) -> None:
    """12 threads submit at once; read-only jobs are unlimited, so every submit must return a queued or running job."""
    results: list[object] = []
    lock = threading.Lock()

    def submit_one() -> None:
        try:
            record = test_only_job_manager.submit("security_test.echo_read_only", {}, confirmed=False)
            outcome: object = record
        except Exception as error:  # noqa: BLE001 - recorded and asserted below, never swallowed
            outcome = error
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=submit_one) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(results) == 12, results
    assert not [item for item in results if isinstance(item, Exception)], results
    job_records = results
    test_only_job_manager.created_job_identifiers.extend(record["job_id"] for record in job_records)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        states = [test_only_job_manager.get_job(record["job_id"])["state"] for record in job_records]
        if all(state in ("succeeded", "failed") for state in states):
            break
        time.sleep(0.2)
    assert all(state == "succeeded" for state in states), states


def test_compute_jobs_never_exceed_the_concurrency_limit(test_only_job_manager) -> None:
    """Six long_compute jobs with a limit of two: at most two run at any sampled moment, and all finish."""
    job_identifiers = []
    for _ in range(6):
        record = test_only_job_manager.submit("security_test.hold_compute", {}, confirmed=True)
        job_identifiers.append(record["job_id"])
    test_only_job_manager.created_job_identifiers.extend(job_identifiers)
    maximum_running_seen = 0
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        states = [test_only_job_manager.get_job(identifier)["state"] for identifier in job_identifiers]
        maximum_running_seen = max(maximum_running_seen, states.count("running"))
        if all(state == "succeeded" for state in states):
            break
        time.sleep(0.05)
    assert maximum_running_seen <= 2, maximum_running_seen
    assert all(state == "succeeded" for state in states), states


@pytest.fixture()
def interrupted_xss_job(run_root: Path) -> Iterator[str]:
    """A finished job whose log contains markup; written before the server starts so it is read from disk."""
    if GUI_BACKEND_SKIP_REASON is not None:
        pytest.skip(GUI_BACKEND_SKIP_REASON)
    job_identifier = f"job_{uuid.uuid4().hex[:16]}"  # lane A requires job_<16 hex>
    job_directory = REPOSITORY_ROOT / "build" / "ffn_observatory" / "gui_jobs" / job_identifier
    job_directory.mkdir(parents=True, exist_ok=True)
    markup_line = '<script>document.title="pwned"</script><img src=x onerror=alert(1)>'
    (job_directory / "stdout.log").write_text(markup_line + "\n", encoding="utf-8")
    (job_directory / "stderr.log").write_text("", encoding="utf-8")
    # Field names must match lane A's persisted job layout (INTERFACES.md section 2; gui/jobs.py _JobState).
    job_document = {
        "job_id": job_identifier, "action_id": "security_test.echo", "title": "XSS fixture", "state": "succeeded",
        "side_effect_class": "read_only", "argv_display": ["echo"], "parameters": {},
        "created_at_utc": "2026-11-13T00:00:00Z", "started_at_utc": "2026-11-13T00:00:00Z",
        "finished_at_utc": "2026-11-13T00:00:01Z", "exit_code": 0, "last_log_line": markup_line,
        "stdout_line_count": 1, "stderr_line_count": 0, "error_message": None, "result": None, "rerun_of": None,
    }
    (job_directory / "job.json").write_text(json.dumps(job_document), encoding="utf-8")
    # The log API reads events.jsonl: one log event per line, then the terminal state event.
    events = [
        {"event_id": 1, "kind": "log", "stream": "stdout", "text": markup_line, "line_number": 1},
        {"event_id": 2, "kind": "state", "state": "succeeded"},
    ]
    (job_directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    try:
        yield job_identifier
    finally:
        shutil.rmtree(job_directory, ignore_errors=True)


@requires_gui_backend
def test_markup_in_a_job_log_is_returned_as_json_text(interrupted_xss_job: str, run_root: Path) -> None:
    server = start_gui_server_on_run_root(run_root)
    try:
        response = raw_http_request(server.port, "GET",
                                    f"/api/jobs/{interrupted_xss_job}/log?after_line=0&stream=both",
                                    headers={"X-Observatory-Token": server.session_token})
        assert response.status == 200, response.status
        assert response.headers.get("content-type", "").startswith("application/json"), response.headers
        lines = response.body_json()["lines"]
        assert any(line["text"].startswith("<script>document.title") for line in lines), lines
        assert not response.body_bytes.startswith(b"<"), "the log endpoint must not return HTML"
    finally:
        stop_gui_server(server)


def _write_interfaces_shaped_terminal_job(markup_line: str) -> str:
    """Only job.json, stdout.log and stderr.log, exactly as INTERFACES.md section 2 persists a finished job.

    No events.jsonl: lane A's own event file must not be needed to reload or to read the log (decision D13).
    """
    job_identifier = f"job_{uuid.uuid4().hex[:16]}"
    job_directory = REPOSITORY_ROOT / "build" / "ffn_observatory" / "gui_jobs" / job_identifier
    job_directory.mkdir(parents=True, exist_ok=True)
    (job_directory / "stdout.log").write_text(markup_line + "\n", encoding="utf-8")
    (job_directory / "stderr.log").write_text("", encoding="utf-8")
    job_document = {
        "job_id": job_identifier, "action_id": "security_test.echo_read_only", "title": "XSS fixture (D13 shape)",
        "state": "succeeded", "side_effect_class": "read_only", "argv_display": ["echo"], "parameters": {},
        "created_at_utc": "2026-11-13T00:00:00Z", "started_at_utc": "2026-11-13T00:00:00Z",
        "finished_at_utc": "2026-11-13T00:00:01Z", "exit_code": 0, "last_log_line": markup_line,
        "stdout_line_count": 1, "stderr_line_count": 0, "error_message": None, "result": None, "rerun_of": None,
    }
    (job_directory / "job.json").write_text(json.dumps(job_document), encoding="utf-8")
    return job_identifier


@requires_gui_backend
def test_markup_log_reloads_from_interfaces_files_only(run_root: Path) -> None:
    markup_line = "<script>document.title='pwned'</script>"
    job_identifier = _write_interfaces_shaped_terminal_job(markup_line)
    try:
        server = start_gui_server_on_run_root(run_root)
        try:
            response = raw_http_request(server.port, "GET",
                                        f"/api/jobs/{job_identifier}/log?after_line=0&stream=both",
                                        headers={"X-Observatory-Token": server.session_token})
            assert response.status == 200, response.status
            assert response.headers.get("content-type", "").startswith("application/json")
            texts = [line["text"] for line in response.body_json()["lines"]]
            assert any(text.startswith("<script>document.title") for text in texts), texts
        finally:
            stop_gui_server(server)
    finally:
        shutil.rmtree(REPOSITORY_ROOT / "build" / "ffn_observatory" / "gui_jobs" / job_identifier, ignore_errors=True)


@requires_gui_backend
def test_shutdown_route_needs_the_token_and_the_server_keeps_running(gui_server) -> None:
    token_problem_headers = (json_post_headers(None), json_post_headers("f" * 64))
    for headers in token_problem_headers:
        response = raw_http_request(gui_server.port, "POST", "/api/server/shutdown", headers=headers, body_bytes=b"{}")
        assert response.status == 401, (headers, response.status)  # decision D13
        assert_error_envelope(response)
    origin_problem_response = raw_http_request(
        gui_server.port, "POST", "/api/server/shutdown",
        headers=json_post_headers(gui_server.session_token, origin_port=9), body_bytes=b"{}")
    assert origin_problem_response.status == 403, origin_problem_response.status  # Origin problems are 403
    assert_error_envelope(origin_problem_response)
    health = raw_http_request(gui_server.port, "GET", "/api/health")
    assert health.status == 200, "server stopped after an unauthenticated shutdown request"


def test_security_suite_scratch_directory_is_under_build() -> None:
    """Every write in this module must land under the worktree's build/ directory."""
    scratch_path = scratch_directory_under_build("location_probe")
    assert (REPOSITORY_ROOT / "build").resolve() in scratch_path.resolve().parents
    assert os.path.isdir(scratch_path)


def test_observatory_route_urls_never_stack_hashes() -> None:
    """The launcher prints ``.../#/home``; a route must replace that hash, never follow it."""
    from tests.ffn_gui_support import observatory_route_url

    assert observatory_route_url("http://127.0.0.1:8000/#/home", "#/runs") == "http://127.0.0.1:8000/#/runs"
    assert observatory_route_url("http://localhost:9/", "#/guide") == "http://localhost:9/#/guide"
    with pytest.raises(ValueError, match="not a loopback"):
        observatory_route_url("https://example.com/#/home", "#/runs")
