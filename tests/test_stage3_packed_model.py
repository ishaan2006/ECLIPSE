import numpy as np
import pytest

from compiler.export_stage3_integer_parameters import build_integer_parameter_ir
from compiler.pack_stage3_model import decode_grouped_int4, encode_grouped_int4, pack_ir, unpack_ir


def test_grouped_int4_known_signed_codes_and_clipping():
    weights = np.asarray([-127, -126, -9, -8, -1, 0, 1, 8, 9, 18, 19, 37, 55, 90, 126, 127], dtype=np.int8)
    payload, reconstructed = encode_grouped_int4(weights, 16)
    assert len(payload) == 9
    assert payload[-1] == 19
    assert reconstructed.tolist() == [-127, -127, 0, 0, 0, 0, 0, 0, 0, 19, 19, 38, 57, 95, 127, 127]
    np.testing.assert_array_equal(decode_grouped_int4(payload, 16, 16), reconstructed)
    with pytest.raises(ValueError):
        decode_grouped_int4(payload[:-1], 16, 16)


def test_packed_ir_roundtrip_is_reconstructed_model_with_raw_tensors_preserved():
    state = {'projection.weight': np.arange(-16, 16, dtype=np.float32).reshape(2, 16) / 16,
             'projection.frozen_shift': np.asarray([4]),
             'token_embedding.weight': np.asarray([[0.25, -0.5]], dtype=np.float32),
             'final_norm.weight': np.asarray([1, 1], dtype=np.float32)}
    meta, blob = build_integer_parameter_ir(state, {})
    packed_meta, payload = pack_ir(meta, blob, 16)
    restored_meta, restored = unpack_ir(packed_meta, payload)
    assert restored_meta['activation_tables'] == meta['activation_tables']
    for record in packed_meta['records']:
        start = record['original_offset']
        end = start + record['original_length']
        if record['codec'] == 'raw':
            assert restored[start:end] == blob[start:end]
        else:
            original = np.frombuffer(blob[start:end], dtype=np.int8)
            expected = encode_grouped_int4(original, 16)[1]
            assert restored[start:end] == expected.tobytes()
    with pytest.raises(ValueError, match='trailing'):
        unpack_ir(packed_meta, payload + b'0')


def test_pack_stage3_appvars_manifest_and_sectors():
    import json
    from pathlib import Path
    manifest_path = Path("build/S3-T21/manifest.json")
    if not manifest_path.exists():
        pytest.skip("S3-T21 output not built yet")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["format"] == "stage3_packed_appvars_v1"
    assert data["sectors_used"] <= data["sectors_budget"]
    assert data["sectors_used"] <= 42
    assert len(data["appvars"]) == data["appvar_count"]


def test_stage3_device_bundle_manifest_and_sectors():
    import json
    from pathlib import Path

    bundle_manifest = Path("build/stage3_device_bundle/manifest.json")
    if not bundle_manifest.exists():
        pytest.skip("Device bundle not built yet")
    data = json.loads(bundle_manifest.read_text(encoding="utf-8"))
    assert data["bundle_name"] == "stage3_device_bundle_v1"
    assert data["sectors_used"] <= 42
    assert data["file_count"] == len(data["files"])
    assert data["file_count"] >= 6
    assert "ECLCHAT.8xp" in data["files"]
    assert "S3ACO.8xv" in data["files"]
    assert "S3TKN.8xv" in data["files"]
    assert "S3TAB.8xv" in data["files"]

