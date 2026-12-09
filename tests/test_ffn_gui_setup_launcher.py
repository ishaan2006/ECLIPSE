from __future__ import annotations

import select
import socket
import subprocess
import time
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _unused_loopback_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _start_and_stop_launcher(repository_root: Path) -> None:
    port = _unused_loopback_port()
    process = subprocess.Popen(
        [str(repository_root / "observatory.sh"), "--yes", "--no-browser", "--port", str(port)],
        cwd=repository_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert process.stdout is not None
    output_lines: list[str] = []
    deadline = time.monotonic() + 90
    observable_url = None
    while time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], 0.2)
        if ready:
            line = process.stdout.readline()
            output_lines.append(line)
            if line.startswith("OBSERVATORY_URL="):
                observable_url = line.strip().split("=", 1)[1]
                break
        if process.poll() is not None:
            break
    if observable_url is None:
        process.kill()
        output, _ = process.communicate(timeout=10)
        pytest.fail(f"launcher did not print its URL; output={''.join(output_lines)}{output}")
    assert observable_url == f"http://127.0.0.1:{port}/#/home"
    deadline = time.monotonic() + 15
    health_response = None
    while time.monotonic() < deadline:
        try:
            health_response = subprocess.run(
                ["curl", "--fail", "--silent", f"http://127.0.0.1:{port}/api/health"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3,
            ).stdout
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            time.sleep(0.2)
    assert health_response is not None and '"status": "ok"' in health_response
    process.send_signal(2)
    try:
        exit_code = process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        pytest.fail("launcher did not exit after SIGINT")
    assert exit_code == 0, "launcher did not shut down cleanly: " + "".join(output_lines)


def _link_shared_assets_for_clone(clone_root: Path) -> None:
    source_venv = REPOSITORY_ROOT / ".venv"
    if source_venv.exists():
        (clone_root / ".venv").symlink_to(source_venv.resolve(), target_is_directory=True)
    for name in ("third_party", "datasets", "CEdev"):
        source_path = REPOSITORY_ROOT / name
        if source_path.exists():
            (clone_root / name).symlink_to(source_path.resolve(), target_is_directory=True)


def test_observatory_script_starts_health_server_and_stops_on_sigint() -> None:
    _start_and_stop_launcher(REPOSITORY_ROOT)


def test_fresh_local_clone_can_start_observatory_offline(tmp_path: Path) -> None:
    clone_root = tmp_path / "fresh-clone"
    subprocess.run(
        ["git", "clone", "--local", "--no-hardlinks", str(REPOSITORY_ROOT), str(clone_root)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    _link_shared_assets_for_clone(clone_root)
    _start_and_stop_launcher(clone_root)
