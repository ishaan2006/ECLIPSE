"""Repository sandbox for every path the GUI touches (INTERFACES.md section 4).

Paths are resolved with Path.resolve() (symlinks followed). A resolved path must sit under an allowed root:
the repository root, the real targets of the shared-asset links, and the extra roots in
build/ffn_observatory/gui_config.json. Any path with a component named eclipse_private or .git is always refused.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.ffn_observatory.gui.security import GuiRequestRejected
from tools.ffn_observatory.storage import DATABASE_FILE_NAME, MANIFEST_FILE_NAME

SHARED_ASSET_LINK_NAMES = (".venv", "third_party", "CEdev", "datasets")
DENIED_PATH_COMPONENT_NAMES = frozenset({"eclipse_private", ".git"})
ALWAYS_LISTED_HIDDEN_NAMES = frozenset({".gitignore"})
READABLE_CONTENT_TYPES_BY_EXTENSION = {
    ".json": "application/json; charset=utf-8",
    ".jsonl": "application/x-ndjson; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}
MAXIMUM_READ_BYTES = 5 * 1024 * 1024
GUI_CONFIG_RELATIVE_PATH = Path("build/ffn_observatory/gui_config.json")


class SandboxRefusal(GuiRequestRejected, ValueError):
    """A path the sandbox refuses. It is a ValueError so registry validation wraps it as a parameter error."""


@dataclass(frozen=True)
class ReadableFileContent:
    path: Path
    content_type: str
    body: bytes


def read_extra_allowed_roots_from_config(repository_root: Path) -> tuple[str, ...]:
    """Read extra_allowed_roots from build/ffn_observatory/gui_config.json. A malformed file fails at startup."""
    config_path = Path(repository_root) / GUI_CONFIG_RELATIVE_PATH
    if not config_path.is_file():
        return ()
    try:
        configuration = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{config_path} is not valid JSON ({error}). Fix or delete the file, then restart the server.") from error
    if not isinstance(configuration, dict):
        raise TypeError(f"{config_path} must be a JSON object. Fix or delete the file, then restart the server.")
    extra_roots = configuration.get("extra_allowed_roots", [])
    if not isinstance(extra_roots, list) or not all(isinstance(item, str) for item in extra_roots):
        raise ValueError(f"extra_allowed_roots in {config_path} must be a list of folder paths. Fix the file and restart.")
    return tuple(extra_roots)


class RepositorySandbox:
    """Implements the SandboxPolicy protocol from registry.py plus list and read helpers for the fs API."""

    def __init__(self, repository_root: Path, extra_allowed_roots: Iterable[str | Path] = ()) -> None:
        self._repository_root = Path(repository_root).resolve()
        if not self._repository_root.is_dir():
            raise ValueError(f"repository root {self._repository_root} is not a folder")
        roots: list[Path] = [self._repository_root]
        for link_name in SHARED_ASSET_LINK_NAMES:
            link_path = self._repository_root / link_name
            if link_path.is_symlink() and link_path.resolve().is_dir():
                roots.append(link_path.resolve())
        build_directory = self._repository_root / "build"
        if build_directory.is_dir():
            for build_child in sorted(build_directory.iterdir()):
                if build_child.is_symlink() and build_child.resolve().is_dir():
                    roots.append(build_child.resolve())
        for extra_root in extra_allowed_roots:
            resolved_extra_root = Path(extra_root).expanduser().resolve()
            if not resolved_extra_root.is_dir():
                raise ValueError(f"extra allowed root {extra_root} is not a folder. Remove it in Setup or create the folder.")
            roots.append(resolved_extra_root)
        self._allowed_roots = tuple(dict.fromkeys(roots))

    @property
    def repository_root(self) -> Path:
        return self._repository_root

    @property
    def allowed_roots(self) -> tuple[Path, ...]:
        return self._allowed_roots

    @property
    def build_directory(self) -> Path:
        return (self._repository_root / "build").resolve()

    def resolve_existing_path(self, path_text: str) -> Path:
        resolved_path = self._resolve_inside_allowed_roots(path_text)
        if not resolved_path.exists():
            raise SandboxRefusal(
                404,
                "path_not_found",
                f"{path_text!r} does not exist. Check the spelling, or pick the path with the folder browser.",
            )
        return resolved_path

    def resolve_new_output_path(self, path_text: str) -> Path:
        resolved_path = self._resolve_inside_allowed_roots(path_text)
        if not resolved_path.parent.is_relative_to(self.build_directory):
            raise SandboxRefusal(
                403,
                "output_outside_build",
                f"{path_text!r} is a new output, and new outputs must go inside build/. Use a name such as build/my_run.",
            )
        if os.path.lexists(resolved_path):
            raise SandboxRefusal(
                409,
                "output_exists",
                f"{path_text!r} already exists, and the tool refuses to overwrite it. Choose a new name.",
            )
        return resolved_path

    def resolve_run_directory(self, path_text: str) -> Path:
        resolved_path = self.resolve_existing_path(path_text)
        if not resolved_path.is_dir():
            raise SandboxRefusal(
                400,
                "path_wrong_kind",
                f"{path_text!r} is a file. Pick the run folder that contains {MANIFEST_FILE_NAME}.",
            )
        if not (resolved_path / MANIFEST_FILE_NAME).is_file() or not (resolved_path / DATABASE_FILE_NAME).is_file():
            raise SandboxRefusal(
                400,
                "not_a_run_directory",
                f"{path_text!r} has no {MANIFEST_FILE_NAME} and {DATABASE_FILE_NAME}. Choose a folder made by collect.",
            )
        return resolved_path

    def create_new_folder_inside_build(self, path_text: str) -> Path:
        """Make one new folder strictly inside build/. Its parent must already exist; nothing else is created."""
        resolved_path = self._resolve_inside_allowed_roots(path_text)
        if resolved_path == self.build_directory or not resolved_path.is_relative_to(self.build_directory):
            raise SandboxRefusal(
                403,
                "folder_outside_build",
                f"{path_text!r} is not inside build/. New folders can only be made inside build/, such as build/my_folder.",
            )
        if not resolved_path.parent.is_dir():
            raise SandboxRefusal(
                400,
                "parent_folder_missing",
                f"The parent folder of {path_text!r} does not exist. Pick an existing folder inside build/ as the parent.",
            )
        if os.path.lexists(resolved_path):
            raise SandboxRefusal(409, "folder_exists", f"{path_text!r} already exists. Choose a new name.")
        resolved_path.mkdir()
        return resolved_path

    def list_directory(self, path_text: str | None) -> dict[str, Any]:
        """Entries of one folder. Hidden names, eclipse_private, .git and links that leave the roots are not listed."""
        directory = self._repository_root if not path_text else self.resolve_existing_path(path_text)
        if not directory.is_dir():
            raise SandboxRefusal(400, "path_wrong_kind", f"{path_text!r} is a file, not a folder. Pick a folder to list.")
        entries: list[dict[str, Any]] = []
        for child in directory.iterdir():
            if child.name in DENIED_PATH_COMPONENT_NAMES:
                continue
            if child.name.startswith(".") and child.name not in ALWAYS_LISTED_HIDDEN_NAMES:
                continue
            entry = self._entry_for_child(child)
            if entry is not None:
                entries.append(entry)
        entries.sort(key=lambda entry: (entry["kind"] != "directory", entry["name"].lower()))
        return {"path": self.display_path(directory), "entries": entries}

    def read_allowed_file(self, path_text: str) -> ReadableFileContent:
        resolved_path = self.resolve_existing_path(path_text)
        if not resolved_path.is_file():
            raise SandboxRefusal(400, "path_wrong_kind", f"{path_text!r} is a folder. Pick a file to read.")
        extension = resolved_path.suffix.lower()
        content_type = READABLE_CONTENT_TYPES_BY_EXTENSION.get(extension)
        if content_type is None:
            allowed = ", ".join(sorted(READABLE_CONTENT_TYPES_BY_EXTENSION))
            raise SandboxRefusal(
                403,
                "extension_not_readable",
                f"Files ending in {extension or 'no extension'} are not shown in the GUI. Readable types: {allowed}.",
            )
        size_bytes = resolved_path.stat().st_size
        if size_bytes > MAXIMUM_READ_BYTES:
            raise SandboxRefusal(
                413,
                "file_too_large",
                f"{path_text!r} is {size_bytes} bytes; the GUI reads files up to {MAXIMUM_READ_BYTES} bytes. "
                "Open it with a text editor instead.",
            )
        return ReadableFileContent(path=resolved_path, content_type=content_type, body=resolved_path.read_bytes())

    def display_path(self, resolved_path: Path) -> str:
        if resolved_path == self._repository_root:
            return "."
        if resolved_path.is_relative_to(self._repository_root):
            return resolved_path.relative_to(self._repository_root).as_posix()
        return str(resolved_path)

    def display_argument_text(self, argument_text: str) -> str:
        """Shorten the repository prefix in an argv element for display only. Never used to build commands."""
        repository_text = str(self._repository_root)
        if argument_text == repository_text:
            return "."
        return argument_text.replace(repository_text + os.sep, "")

    def _resolve_inside_allowed_roots(self, path_text: str) -> Path:
        if not isinstance(path_text, str) or not path_text.strip():
            raise SandboxRefusal(400, "path_missing", "A path is required. Enter a path inside the repository, such as build/.")
        if "\x00" in path_text:
            raise SandboxRefusal(400, "path_contains_nul_byte", "The path contains a NUL byte, which is never allowed. Remove it.")
        raw_candidate = Path(path_text)
        candidate = raw_candidate if raw_candidate.is_absolute() else self._repository_root / raw_candidate
        resolved_path = candidate.resolve(strict=False)
        containing_root = next((root for root in self._allowed_roots if resolved_path.is_relative_to(root)), None)
        if containing_root is None:
            raise SandboxRefusal(
                403,
                "path_outside_sandbox",
                f"{path_text!r} resolves to {resolved_path}, which is outside the folders the GUI may use. "
                "Choose a path inside the repository.",
            )
        denied_parts = set(raw_candidate.parts) | set(resolved_path.relative_to(containing_root).parts)
        if denied_parts & DENIED_PATH_COMPONENT_NAMES:
            raise SandboxRefusal(
                403,
                "path_denied",
                f"{path_text!r} is inside a location the GUI never reads (private or git internals). Choose another path.",
            )
        return resolved_path

    def _entry_for_child(self, child: Path) -> dict[str, Any] | None:
        try:
            resolved_child = child.resolve(strict=True)
        except OSError:
            # A dangling link cannot be listed safely; skip it instead of failing the whole folder.
            return None
        containing_root = next((root for root in self._allowed_roots if resolved_child.is_relative_to(root)), None)
        if containing_root is None:
            return None
        if DENIED_PATH_COMPONENT_NAMES & set(resolved_child.relative_to(containing_root).parts):
            return None
        if resolved_child.is_dir():
            kind, size_bytes, extension = "directory", 0, ""
        elif resolved_child.is_file():
            kind, size_bytes, extension = "file", resolved_child.stat().st_size, resolved_child.suffix.lower()
        else:
            return None
        modified_at_utc = datetime.fromtimestamp(resolved_child.stat().st_mtime, UTC).isoformat(timespec="seconds")
        return {
            "name": child.name,
            "kind": kind,
            "size_bytes": size_bytes,
            "modified_at_utc": modified_at_utc,
            "extension": extension,
        }
