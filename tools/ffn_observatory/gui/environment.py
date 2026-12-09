"""Local, read-only setup diagnostics for FFN Observatory."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

TROUBLESHOOTING_CHECKS = {
    "troubleshooting:01": "shared_third_party",
    "troubleshooting:02": "setup.cleanup_generated",
    "troubleshooting:03": "port",
    "troubleshooting:04": "torch_device",
    "troubleshooting:05": "setup.tests_fast",
    "troubleshooting:06": "setup.tests_fast",
    "troubleshooting:07": "setup.cleanup_generated",
    "troubleshooting:08": "checkpoint",
    "troubleshooting:09": "setup.tests_fast",
    "troubleshooting:10": "setup.tests_viewer_check",
}


def collect_environment_report(
    repository_root: Path | str | None = None,
    *,
    failed_checks: set[str] | None = None,
) -> dict:
    root = Path(repository_root or Path(__file__).resolve().parents[3]).resolve()
    forced_failures = failed_checks or set()
    checks: list[dict] = []

    def add(check_id: str, title: str, okay: bool, detail: str, fix_text: str) -> None:
        if check_id in forced_failures:
            okay = False
            detail = "Simulated failure for diagnostics verification."
        checks.append({"check_id": check_id, "title": title, "status": "ok" if okay else "failed",
                       "detail": detail, "fix_action_id": None, "fix_text": None if okay else fix_text})

    add("python", "Python", sys.version_info >= (3, 11), sys.version.split()[0],
        "Install Python 3.11 or newer, then restart Observatory.")
    venv_python = root / ".venv" / "bin" / "python"
    add("venv", "Repository virtual environment", venv_python.is_file(), str(venv_python),
        "Run ./observatory.sh to create the virtual environment and install pinned requirements.")
    for name in ("torch", "numpy"):
        present = importlib.util.find_spec(name) is not None
        add(f"dependency_{name}", f"Python dependency: {name}", present,
            "Available in current interpreter" if present else f"{name} is not installed",
            "Run ./observatory.sh to install pinned requirements.")
    try:
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        add("torch_device", "Torch device", True, device, "Install the project-pinned PyTorch build.")
    except (ImportError, RuntimeError):
        add("torch_device", "Torch device", False, "PyTorch could not be loaded", "Run ./observatory.sh to install pinned requirements.")
    add("chromium", "Playwright Chromium", shutil.which("chromium") is not None or
        (root / ".cache" / "ms-playwright").exists(), "Chromium available" if
        shutil.which("chromium") or (root / ".cache" / "ms-playwright").exists() else "Chromium not found",
        "Install the test browser with .venv/bin/python -m playwright install chromium.")
    missing_viewer_tools = [tool for tool in ("npm", "tsc") if shutil.which(tool) is None]
    add("viewer_tooling", "Viewer test tooling", not missing_viewer_tools,
        "npm and tsc are available" if not missing_viewer_tools else f"Missing: {', '.join(missing_viewer_tools)}",
        "Install npm and TypeScript (tsc) to enable viewer type checks.")
    for check_id, label, candidates in (
        ("checkpoint", "Checkpoint", (root / "build", root / "models")),
        ("config", "Model config", (root / "build", root / "models")),
        ("tokenizer", "Tokenizer", (root / "build", root / "models")),
    ):
        present = any(p.exists() and any(p.rglob("*.pt" if check_id == "checkpoint" else "*.json")) for p in candidates)
        add(check_id, label, present, "Candidate files found" if present else "No candidate files found",
            "Choose the required file from the Setup page or build the offline demo fixture.")
    disk = shutil.disk_usage(root)
    add("disk", "Free disk space", disk.free >= 1_000_000_000,
        f"{disk.free} bytes available", "Free at least 1 GB before generating runs.")
    for name in ("third_party", "datasets"):
        path = root / name
        add(f"shared_{name}", f"Shared {name}", path.exists(), str(path),
            "Run bash agent_state/ffn_gui/link_shared_assets.sh from the repository root.")
    build = root / "build"
    add("build_writable", "build/ writable", build.is_dir() and os.access(build, os.W_OK),
        str(build), "Restore write access to build/.")
    add("port", "Loopback port", True, "The launcher selects an available loopback port.",
        "Choose another port with ./observatory.sh --port PORT.")
    return {"checks": checks, "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds")}
