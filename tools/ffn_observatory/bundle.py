"""Create and validate reproducible FFN Observatory investigation bundles.

Bundles contain a JSON investigation specification and explicitly selected assets only.
No bundled command is ever executed while validating or unpacking a bundle.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
INVESTIGATION_FILE = "investigation.json"
README_FILE = "README.md"
CHECKSUMS_FILE = "checksums.json"
BUNDLE_TYPES = {"reopenable", "portable-inspection", "rerunnable-with-external-inputs"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_PARTS = {"weights", "checkpoints", "credentials", "secrets", "auth", "corpus", "raw_text"}


class BundleError(ValueError):
    """The bundle is malformed, unsafe, or has invalid checksums."""


@dataclass(frozen=True)
class ExplicitInclusionConfig:
    allow_checkpoints: bool = False
    allow_raw_text: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ExplicitInclusionConfig:
        if not data:
            return cls()
        return cls(
            allow_checkpoints=bool(data.get("allow_checkpoints", False)),
            allow_raw_text=bool(data.get("allow_raw_text", False)),
        )


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _safe_relative(
    name: str,
    *,
    inclusion: ExplicitInclusionConfig | None = None,
    check_inclusion: bool = True,
) -> str:
    if not isinstance(name, str) or not name or "\\" in name:
        raise BundleError(f"invalid relative asset path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise BundleError(f"unsafe asset path: {name!r}")
    if path.parts[0].endswith(":"):
        raise BundleError(f"absolute asset path is forbidden: {name!r}")
    lower_parts = [part.lower() for part in path.parts]
    if any(p in {"credentials", "secrets", "auth", "passwords"} for p in lower_parts):
        raise BundleError(f"sensitive credential asset is forbidden: {name!r}")

    if check_inclusion:
        is_checkpoint = any(
            part in {"weights", "checkpoints"} or part.endswith((".pt", ".pth", ".safetensors"))
            for part in lower_parts
        )
        if is_checkpoint and (not inclusion or not inclusion.allow_checkpoints):
            raise BundleError(f"sensitive or model-weight asset requires explicit inclusion configuration: {name!r}")

        is_raw_text = any(
            part in {"raw", "texts", "corpus", "raw_text"} or "raw_text" in part
            for part in lower_parts
        )
        if is_raw_text and (not inclusion or not inclusion.allow_raw_text):
            raise BundleError(f"raw text or corpus asset requires explicit inclusion configuration: {name!r}")

    return path.as_posix()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_ids(spec: dict[str, Any]) -> None:
    """Reject UI-order references; filters/selections must use stable IDs."""
    for key in ("filters", "selections"):
        entries = spec.get(key, {})
        if not isinstance(entries, dict):
            raise BundleError(f"{key} must be an object keyed by stable identifiers")
        for item in entries:
            if not isinstance(item, str) or not item.strip() or item.isdecimal():
                raise BundleError(f"{key} contains a transient or empty identifier: {item!r}")
    for key in ("selected_neurons", "selected_samples"):
        if key in spec:
            values = spec[key]
            if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
                raise BundleError(f"{key} must contain stable string IDs")
    if "aligned_comparisons" in spec:
        comps = spec["aligned_comparisons"]
        if isinstance(comps, list):
            for idx, item in enumerate(comps):
                if not isinstance(item, dict):
                    raise BundleError(f"aligned_comparisons item {idx} must be an object")
                if "comparison_id" in item and (not isinstance(item["comparison_id"], str) or not item["comparison_id"]):
                    raise BundleError("comparison_id must be a stable string")
        elif isinstance(comps, dict):
            for k in comps:
                if not isinstance(k, str) or not k.strip() or k.isdecimal():
                    raise BundleError(f"aligned_comparisons key must be a stable identifier: {k!r}")
        else:
            raise BundleError("aligned_comparisons must be a list or dict")


def _validate_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise BundleError(f"unsupported investigation schema; expected version {SCHEMA_VERSION}")
    if manifest.get("bundle_type") not in BUNDLE_TYPES:
        raise BundleError("bundle_type must be reopenable, portable-inspection, or rerunnable-with-external-inputs")
    runs = manifest.get("source_runs")
    if not isinstance(runs, list) or not runs:
        raise BundleError("source_runs must be a nonempty list")
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("run_id"), str) or not run["run_id"]:
            raise BundleError("each source run needs a stable run_id")
        if not isinstance(run.get("fingerprint"), str) or not run["fingerprint"]:
            raise BundleError("each source run needs a fingerprint")
    _validate_ids(manifest)
    assets = manifest.get("assets", [])
    if not isinstance(assets, list):
        raise BundleError("assets must be a list")
    inclusion = ExplicitInclusionConfig.from_dict(manifest.get("explicit_inclusion"))
    normalized = []
    seen = set()
    for asset in assets:
        if not isinstance(asset, dict):
            raise BundleError("asset entries must be objects")
        path = _safe_relative(asset.get("path"), inclusion=inclusion)
        if path in {INVESTIGATION_FILE, README_FILE, CHECKSUMS_FILE} or path in seen:
            raise BundleError(f"reserved or duplicate asset path: {path}")
        seen.add(path)
        normalized.append({**asset, "path": path})
    manifest = dict(manifest)
    manifest["assets"] = normalized
    return manifest


def create_bundle(
    specification: dict[str, Any],
    output: str | Path,
    *,
    assets: dict[str, str | Path | bytes] | None = None,
    portable: bool = False,
    bundle_type: str | None = None,
    zip_format: bool | None = None,
    explicit_inclusion: ExplicitInclusionConfig | dict[str, Any] | None = None,
    principal: str = "bundle",
    split_policy: Any | None = None,
) -> Path:
    """Create a directory or ZIP bundle. Asset paths are bundle-relative and explicitly allowlisted."""
    spec = dict(specification)
    spec["schema_version"] = SCHEMA_VERSION
    selected_type = bundle_type or ("portable-inspection" if portable else "reopenable")
    spec["bundle_type"] = selected_type

    # Split-access guard: verify that source runs and declared splits do not leak protected data
    for run in spec.get("source_runs", []):
        if run.get("scope") in ("probe", "final_eval") or run.get("split") in ("probe", "final_eval") or run.get("protected") is True:
            from tools.ffn_observatory.research.split_access import SplitAccessDenied, SplitPolicy
            policy = split_policy or SplitPolicy.default()
            target_split = run.get("split") or run.get("scope") or "probe"
            if principal not in policy.principals_for(target_split):
                raise SplitAccessDenied(f"bundle creation cannot include protected split {target_split!r} for principal {principal!r}")

    inclusion = (
        explicit_inclusion
        if isinstance(explicit_inclusion, ExplicitInclusionConfig)
        else ExplicitInclusionConfig.from_dict(explicit_inclusion)
    )
    if explicit_inclusion is not None or "explicit_inclusion" in specification:
        spec["explicit_inclusion"] = {
            "allow_checkpoints": inclusion.allow_checkpoints,
            "allow_raw_text": inclusion.allow_raw_text,
        }

    asset_data: dict[str, bytes] = {}
    for name, source in (assets or {}).items():
        rel = _safe_relative(name, inclusion=inclusion)
        if rel in {INVESTIGATION_FILE, README_FILE, CHECKSUMS_FILE} or rel in asset_data:
            raise BundleError(f"reserved or duplicate asset path: {rel}")
        if isinstance(source, bytes):
            data = source
        else:
            src = Path(source)
            if not src.exists():
                raise BundleError(f"missing asset source: {src}")
            if src.is_symlink():
                raise BundleError(f"asset cannot be a symlink: {src}")
            if not src.is_file():
                raise BundleError(f"asset must be a regular file: {src}")
            data = src.read_bytes()
        # SQLite and selected trace shards are suitable; generic text/raw corpora and credentials are not.
        if b"BEGIN PRIVATE KEY" in data or b"api_key" in data.lower() or b"password" in data.lower():
            raise BundleError(f"asset appears to contain credentials: {rel}")
        if not inclusion.allow_raw_text and any(part.lower() in {"raw", "texts", "corpus"} for part in PurePosixPath(rel).parts):
            raise BundleError(f"raw corpus assets require explicit inclusion configuration: {rel}")
        asset_data[rel] = data
    spec["assets"] = [{"path": name, "sha256": _sha256(data), "size_bytes": len(data)} for name, data in sorted(asset_data.items())]
    spec = _validate_manifest(spec)
    if selected_type == "portable-inspection" and not any(x["path"].endswith((".sqlite", ".db")) for x in spec["assets"]):
        raise BundleError("portable-inspection requires an explicitly selected SQLite aggregate database")
    if selected_type == "rerunnable-with-external-inputs":
        inputs = spec.get("external_inputs")
        if not isinstance(inputs, list) or not inputs:
            raise BundleError("rerunnable bundles must declare external_inputs")
    checksums = {INVESTIGATION_FILE: _sha256(_json_bytes(spec))}
    checksums.update({name: _sha256(data) for name, data in asset_data.items()})
    readme = (
        "# FFN Observatory investigation\n\n"
        f"Bundle type: `{selected_type}`.\n\n"
        "This bundle contains only the investigation specification and explicitly selected assets. "
        "Bundled notes are annotations, and rerun commands are descriptive text; nothing is executed on import.\n"
    ).encode()
    checksums[README_FILE] = _sha256(readme)
    checks_bytes = _json_bytes({"algorithm": "sha256", "files": dict(sorted(checksums.items()))})
    payload = {INVESTIGATION_FILE: _json_bytes(spec), README_FILE: readme, CHECKSUMS_FILE: checks_bytes}
    payload.update(asset_data)
    destination = Path(output)
    as_zip = zip_format if zip_format is not None else destination.suffix.lower() == ".zip"
    if as_zip:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in sorted(payload.items()):
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    archive.writestr(info, data)
            os.replace(tmp_path, destination)
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        if destination.exists():
            raise BundleError(f"output already exists: {destination}")
        destination.mkdir(parents=True)
        for name, data in payload.items():
            target = destination.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return destination


def _read_bundle(source: str | Path) -> dict[str, bytes]:
    path = Path(source)
    if path.is_dir():
        result = {}
        for file in path.rglob("*"):
            if file.is_symlink():
                raise BundleError(f"symlink in bundle: {file.relative_to(path)}")
            if file.is_file():
                rel = file.relative_to(path).as_posix()
                _safe_relative(rel, check_inclusion=False)
                result[rel] = file.read_bytes()
        return result
    result = {}
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                rel = _safe_relative(info.filename.rstrip("/"), check_inclusion=False)
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise BundleError(f"symlink in bundle: {rel}")
                if info.is_dir():
                    continue
                if rel in result:
                    raise BundleError(f"duplicate archive member: {rel}")
                result[rel] = archive.read(info)
    except (OSError, zipfile.BadZipFile) as exc:
        raise BundleError(f"cannot read bundle: {exc}") from exc
    return result


def validate_bundle(source: str | Path) -> dict[str, Any]:
    """Verify schema, member set, and SHA-256 for every bundled file."""
    files = _read_bundle(source)
    for required in (INVESTIGATION_FILE, README_FILE, CHECKSUMS_FILE):
        if required not in files:
            raise BundleError(f"missing required file: {required}")
    try:
        manifest = _validate_manifest(json.loads(files[INVESTIGATION_FILE]))
        check_doc = json.loads(files[CHECKSUMS_FILE])
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise BundleError(f"invalid bundle JSON: {exc}") from exc
    if check_doc.get("algorithm") != "sha256" or not isinstance(check_doc.get("files"), dict):
        raise BundleError("checksums.json must declare sha256 and a files object")
    expected_paths = {INVESTIGATION_FILE, README_FILE, *[a["path"] for a in manifest["assets"]]}
    missing_assets = expected_paths - set(files)
    if missing_assets:
        raise BundleError(f"missing asset: {min(missing_assets)}")
    unexpected = set(files) - (expected_paths | {CHECKSUMS_FILE})
    if unexpected:
        raise BundleError(f"unexpected unmanifested file: {min(unexpected)}")
    checks = check_doc["files"]
    missing_checks = expected_paths - set(checks)
    if missing_checks:
        raise BundleError(f"missing checksum for: {min(missing_checks)}")
    for name in sorted(expected_paths):
        digest = checks[name]
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest) or _sha256(files[name]) != digest:
            raise BundleError(f"checksum mismatch: {name}")
    for asset in manifest["assets"]:
        if asset.get("sha256") != checks[asset["path"]] or asset.get("size_bytes") != len(files[asset["path"]]):
            raise BundleError(f"asset metadata mismatch: {asset['path']}")
    return manifest


def unpack_bundle(source: str | Path, destination: str | Path) -> Path:
    """Validate first, then extract into a new directory; never overwrite existing files."""
    validate_bundle(source)
    target = Path(destination)
    if target.exists():
        raise BundleError(f"destination already exists: {target}")
    files = _read_bundle(source)
    target.mkdir(parents=True)
    try:
        for name, data in files.items():
            dest = target.joinpath(*PurePosixPath(name).parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target


def export_bundle_from_spec(
    spec_path: str | Path,
    output_path: str | Path,
    *,
    portable: bool = False,
    assets: dict[str, str | Path | bytes] | None = None,
    explicit_inclusion: ExplicitInclusionConfig | dict[str, Any] | None = None,
    bundle_type: str | None = None,
    principal: str = "bundle",
    split_policy: Any | None = None,
) -> Path:
    """CLI and API entry point for 'bundle export --spec ... --output ...'."""
    spec_file = Path(spec_path)
    if not spec_file.is_file():
        raise BundleError(f"specification file not found: {spec_file}")
    specification = json.loads(spec_file.read_text(encoding="utf-8"))
    return create_bundle(
        specification,
        output_path,
        assets=assets,
        portable=portable,
        bundle_type=bundle_type,
        explicit_inclusion=explicit_inclusion,
        principal=principal,
        split_policy=split_policy,
    )


def inspect_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Inspect and return verified summary for 'bundle inspect --input ...'."""
    manifest = validate_bundle(bundle_path)
    return {
        "bundle_type": manifest["bundle_type"],
        "schema_version": manifest["schema_version"],
        "source_runs": manifest["source_runs"],
        "assets_count": len(manifest["assets"]),
        "assets": manifest["assets"],
        "aligned_comparisons": manifest.get("aligned_comparisons"),
        "filters": manifest.get("filters", {}),
        "selections": manifest.get("selections", {}),
        "selected_neurons": manifest.get("selected_neurons", []),
        "view": manifest.get("view", {}),
        "notes": manifest.get("notes"),
        "explicit_inclusion": manifest.get("explicit_inclusion", {}),
    }


create = create_bundle
validate = validate_bundle
unpack = unpack_bundle
export_bundle = export_bundle_from_spec
inspect = inspect_bundle
