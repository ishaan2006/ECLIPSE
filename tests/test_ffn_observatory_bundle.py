from __future__ import annotations

import json
import os
import stat
import zipfile

import pytest

from tools.ffn_observatory.__main__ import main as cli_main
from tools.ffn_observatory.bundle import (
    BundleError,
    ExplicitInclusionConfig,
    create_bundle,
    inspect_bundle,
    unpack_bundle,
    validate_bundle,
)


def spec(**changes):
    value = {
        "source_runs": [{"run_id": "run-123", "fingerprint": "model-sha256-abcd"}],
        "filters": {"layer:2/routed:1": {"active_only": True}},
        "selections": {"neuron:layer:2/routed:1:7": True},
        "selected_neurons": ["layer:2/routed:1/neuron:7"],
        "view": {"metric": "activation_count", "camera": {"x": 1, "y": 2}},
        "notes": "Review this local investigation.",
    }
    value.update(changes)
    return value


def test_zip_create_validate_and_extract_preserves_spec_and_assets(tmp_path):
    source_db = tmp_path / "stats.sqlite"
    source_db.write_bytes(b"sqlite aggregate fixture")
    output = create_bundle(spec(), tmp_path / "case.zip", assets={"runs/run-123/stats.sqlite": source_db}, portable=True)

    manifest = validate_bundle(output)
    assert manifest["schema_version"] == 1
    assert manifest["bundle_type"] == "portable-inspection"
    assert manifest["source_runs"] == spec()["source_runs"]
    assert manifest["assets"][0]["path"] == "runs/run-123/stats.sqlite"

    unpacked = unpack_bundle(output, tmp_path / "unpacked")
    reopened = json.loads((unpacked / "investigation.json").read_text())
    assert reopened["filters"] == spec()["filters"]
    assert reopened["view"] == spec()["view"]
    assert (unpacked / "runs/run-123/stats.sqlite").read_bytes() == source_db.read_bytes()


def test_directory_bundle_and_reopenable_reference_mode(tmp_path):
    out = create_bundle(spec(), tmp_path / "investigation")
    manifest = validate_bundle(out)
    assert manifest["bundle_type"] == "reopenable"
    assert manifest["assets"] == []
    assert (out / "README.md").exists()
    assert (out / "checksums.json").exists()


def test_tampered_asset_and_manifest_are_detected(tmp_path):
    out = create_bundle(spec(), tmp_path / "investigation", assets={"exports/table.csv": b"a,b\n1,2\n"})
    (out / "exports/table.csv").write_text("tampered")
    with pytest.raises(BundleError, match="checksum mismatch"):
        validate_bundle(out)

    out2 = create_bundle(spec(), tmp_path / "other")
    manifest_path = out2 / "investigation.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["bundle_type"] = "made-up"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="checksum mismatch|bundle_type"):
        validate_bundle(out2)


@pytest.mark.parametrize("path", ["../escape", "/absolute", "C:/private/file", "weights/model.bin", "inputs/raw_text.txt"])
def test_unsafe_or_sensitive_assets_rejected(tmp_path, path):
    with pytest.raises(BundleError):
        create_bundle(spec(), tmp_path / "bad.zip", assets={path: b"data"})


def test_stable_ids_required_and_bundle_type_schema_enforced(tmp_path):
    with pytest.raises(BundleError, match="transient"):
        create_bundle(spec(filters={"0": {"x": 1}}), tmp_path / "bad")
    with pytest.raises(BundleError, match="external_inputs"):
        create_bundle(spec(), tmp_path / "bad2.zip", bundle_type="rerunnable-with-external-inputs")
    output = create_bundle(spec(external_inputs=[{"kind": "model", "fingerprint": "abc"}]), tmp_path / "rerun.zip", bundle_type="rerunnable-with-external-inputs")
    assert validate_bundle(output)["bundle_type"] == "rerunnable-with-external-inputs"


def test_zip_rejects_traversal_and_unpack_does_not_overwrite(tmp_path):
    malicious = tmp_path / "malicious.zip"
    with zipfile.ZipFile(malicious, "w") as archive:
        archive.writestr("../outside", "bad")
    with pytest.raises(BundleError, match="unsafe"):
        validate_bundle(malicious)
    valid = create_bundle(spec(), tmp_path / "valid.zip")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(BundleError, match="already exists"):
        unpack_bundle(valid, existing)


def test_sensitive_content_is_rejected(tmp_path):
    with pytest.raises(BundleError, match="credentials"):
        create_bundle(spec(), tmp_path / "bad.zip", assets={"exports/notes.txt": b"password=secret"})


def test_aligned_comparisons_preserved_and_roundtripped(tmp_path):
    comparisons = [
        {
            "comparison_id": "cmp_prompt_01",
            "left_run_id": "run-123",
            "right_run_id": "run-456",
            "alignment": "exact",
            "shift": 0,
            "token_pairs": [["3", "3"], ["+", "+"], ["5", "5"]],
        }
    ]
    s = spec(aligned_comparisons=comparisons)
    out = create_bundle(s, tmp_path / "cmp_bundle")
    manifest = validate_bundle(out)
    assert manifest["aligned_comparisons"] == comparisons

    unpacked = unpack_bundle(out, tmp_path / "cmp_unpacked")
    reopened = json.loads((unpacked / "investigation.json").read_text(encoding="utf-8"))
    assert reopened["aligned_comparisons"] == comparisons

    # Transient decimal identifier rejected
    with pytest.raises(BundleError, match="stable identifier|aligned_comparisons"):
        create_bundle(spec(aligned_comparisons={"0": {"comparison_id": "bad"}}), tmp_path / "bad_cmp")


def test_missing_asset_reporting(tmp_path):
    # Nonexistent source file during bundle creation
    nonexistent = tmp_path / "nonexistent.sqlite"
    with pytest.raises(BundleError, match="missing asset source"):
        create_bundle(spec(), tmp_path / "missing_source.zip", assets={"data/db.sqlite": nonexistent})

    # Asset deleted from bundle directory after manifest creation
    out = create_bundle(spec(), tmp_path / "bundle_dir", assets={"exports/table.csv": b"x,y\n1,2\n"})
    (out / "exports/table.csv").unlink()
    with pytest.raises(BundleError, match="missing asset: exports/table.csv"):
        validate_bundle(out)


def test_symlink_rejection_in_bundle(tmp_path):
    real_file = tmp_path / "real.txt"
    real_file.write_text("content", encoding="utf-8")
    symlink_file = tmp_path / "link.txt"
    os.symlink(real_file, symlink_file)

    # 1. Symlink asset passed to create_bundle
    with pytest.raises(BundleError, match="symlink"):
        create_bundle(spec(), tmp_path / "sym_bundle.zip", assets={"exports/link.txt": symlink_file})

    # 2. Directory bundle with symlink inside
    out_dir = create_bundle(spec(), tmp_path / "dir_bundle")
    dir_sym = out_dir / "exports" / "injected_sym.txt"
    dir_sym.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(real_file, dir_sym)
    with pytest.raises(BundleError, match="symlink in bundle"):
        validate_bundle(out_dir)

    # 3. ZIP bundle with symlink entry
    zip_path = tmp_path / "zip_sym.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("investigation.json", json.dumps(spec(schema_version=1, bundle_type="reopenable", assets=[])))
        archive.writestr("README.md", "notes")
        archive.writestr("checksums.json", json.dumps({"algorithm": "sha256", "files": {}}))
        info = zipfile.ZipInfo("symlink_entry")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "target/path")
    with pytest.raises(BundleError, match="symlink in bundle"):
        validate_bundle(zip_path)


def test_explicit_inclusion_configuration(tmp_path):
    checkpoint_file = tmp_path / "model.pt"
    checkpoint_file.write_bytes(b"synthetic weights data")
    corpus_file = tmp_path / "raw_corpus.txt"
    corpus_file.write_bytes(b"1 + 2 = 3")

    # Rejected without explicit inclusion configuration
    with pytest.raises(BundleError, match="explicit inclusion"):
        create_bundle(spec(), tmp_path / "no_inc.zip", assets={"weights/model.pt": checkpoint_file})
    with pytest.raises(BundleError, match="explicit inclusion"):
        create_bundle(spec(), tmp_path / "no_inc2.zip", assets={"corpus/raw_corpus.txt": corpus_file})

    # Permitted with explicit inclusion
    cfg_ckpt = ExplicitInclusionConfig(allow_checkpoints=True)
    out_ckpt = create_bundle(spec(), tmp_path / "inc_ckpt.zip", assets={"weights/model.pt": checkpoint_file}, explicit_inclusion=cfg_ckpt)
    manifest_ckpt = validate_bundle(out_ckpt)
    assert manifest_ckpt["explicit_inclusion"]["allow_checkpoints"] is True
    assert manifest_ckpt["assets"][0]["path"] == "weights/model.pt"

    cfg_text = ExplicitInclusionConfig(allow_raw_text=True)
    out_text = create_bundle(spec(), tmp_path / "inc_text.zip", assets={"corpus/raw_corpus.txt": corpus_file}, explicit_inclusion=cfg_text)
    manifest_text = validate_bundle(out_text)
    assert manifest_text["explicit_inclusion"]["allow_raw_text"] is True

    # Credentials rejected EVEN WITH explicit inclusion
    with pytest.raises(BundleError, match="credentials"):
        create_bundle(spec(), tmp_path / "bad_cred.zip", assets={"exports/secret.txt": b"password=123"}, explicit_inclusion=ExplicitInclusionConfig(allow_checkpoints=True, allow_raw_text=True))


def test_bundle_export_and_inspect_cli(tmp_path, monkeypatch):
    spec_path = tmp_path / "spec.json"
    spec_data = spec(
        aligned_comparisons=[{"comparison_id": "cmp01", "alignment": "exact"}],
        notes="CLI bundle test note",
    )
    spec_path.write_text(json.dumps(spec_data), encoding="utf-8")
    zip_output = tmp_path / "cli_bundle.zip"

    # Test bundle export CLI
    ret = cli_main(["bundle", "export", "--spec", str(spec_path), "--output", str(zip_output)])
    assert ret == 0
    assert zip_output.is_file()

    # Test bundle inspect helper and CLI
    info = inspect_bundle(zip_output)
    assert info["bundle_type"] == "reopenable"
    assert info["aligned_comparisons"] == [{"comparison_id": "cmp01", "alignment": "exact"}]
    assert info["notes"] == "CLI bundle test note"

    ret_inspect = cli_main(["bundle", "inspect", "--input", str(zip_output)])
    assert ret_inspect == 0
