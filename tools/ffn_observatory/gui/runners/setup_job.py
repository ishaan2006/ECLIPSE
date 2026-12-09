"""Run narrow setup jobs from the GUI with fixed command shapes."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

_CLEANUP_TARGETS = {
    "build/ffn_observatory/demo/fixture": Path("build/ffn_observatory/demo/fixture"),
    "build/ffn_observatory/demo/run-a": Path("build/ffn_observatory/demo/run-a"),
    "build/ffn_observatory/demo/run-b": Path("build/ffn_observatory/demo/run-b"),
    "datasets/ffn_observatory_generated": Path("datasets/ffn_observatory_generated"),
}
_MAKE_TARGETS = {"fast", "emulator", "browser", "viewer-check"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("make", "link-assets", "cleanup"))
    parser.add_argument("target", nargs="?")
    parser.add_argument("--target", dest="cleanup_target")
    args = parser.parse_args()
    root = Path.cwd().resolve()

    if args.operation == "make":
        if args.target not in _MAKE_TARGETS:
            parser.error("unknown fixed test target")
        return subprocess.run(["make", "-C", "tests", args.target], cwd=root, check=False).returncode
    if args.operation == "link-assets":
        return subprocess.run(["bash", "agent_state/ffn_gui/link_shared_assets.sh"], cwd=root, check=False).returncode

    relative_path = _CLEANUP_TARGETS.get(args.cleanup_target or "")
    if relative_path is None:
        parser.error("cleanup target is not an approved regenerable directory")
    target_path = root / relative_path
    resolved = target_path.resolve(strict=False)
    allowed_roots = (root / "build").resolve(), (root / "datasets").resolve()
    path_components = [root / relative_path.parts[0]]
    path_components.extend(root.joinpath(*relative_path.parts[:index]) for index in range(2, len(relative_path.parts) + 1))
    contains_symlink = any(component.is_symlink() for component in path_components)
    if contains_symlink or not any(resolved != allowed_root and allowed_root in resolved.parents for allowed_root in allowed_roots):
        parser.error("cleanup target resolves outside its approved root or is a symlink")
    if resolved in (root / "build").resolve().parents or resolved == root:
        parser.error("cleanup target may not be a root directory")
    if resolved.exists():
        shutil.rmtree(resolved)
    print(f"Removed generated directory: {relative_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
