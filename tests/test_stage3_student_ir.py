"""[host-int] Stage 3 export bytes are lossless and authenticated."""
import numpy as np
import pytest

from compiler.export_stage3_student_into_eclipse_ir import load_stage3_ir, write_stage3_ir


def test_ir_roundtrip_and_corruption(tmp_path):
    weights = {'layer_types': ['mingru'], 'tables': {'sigmoid_u8': list(range(256))},
               'test_codes_int8': np.array([[-127, 0, 127]]), 'test_shift': np.array(8)}
    path = write_stage3_ir(weights, tmp_path, {'checkpoint_sha256': 'fixture'})
    actual = load_stage3_ir(path)
    for name in ('test_codes_int8', 'test_shift'):
        np.testing.assert_array_equal(actual[name].reshape(-1), weights[name].reshape(-1))
    assert actual['tables'] == weights['tables']
    (tmp_path / 'weights.bin').write_bytes(b'bad')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_stage3_ir(path)


def test_committed_golden_tables_and_binary_layout():
    import json
    import struct
    from pathlib import Path

    from reference.stage3_integer_student_reference import build_stage3_student_lookup_tables

    root = Path(__file__).resolve().parents[1] / 'golden/stage3'
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['tables'] == build_stage3_student_lookup_tables()
    assert len(manifest['vectors']) == 3
    for case in manifest['vectors']:
        assert np.frombuffer((root / case['input_file']).read_bytes(), dtype='<u2').tolist() == case['prompt_token_ids']
        records = list(struct.iter_unpack('<HI', (root / case['expected_file']).read_bytes()))
        assert records == list(zip(case['generated_token_ids'], case['logit_fnv1a32'], strict=True))
