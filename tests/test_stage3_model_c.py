"""tests/test_stage3_model_c.py - S3-T22.1 Verify C integer model against Python reference."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

from reference.stage3_integer_model import IntegerStage3Model

REPO_ROOT = Path(__file__).resolve().parent.parent
DYLIB_PATH = REPO_ROOT / "build/libstage3_model.dylib"
SRC_PATH = REPO_ROOT / "calc/infer_stage3_chat/src/stage3_model.c"
HDR_DIR = REPO_ROOT / "calc/infer_stage3_chat/src"
_FAST_DIR = REPO_ROOT / "build/S3-T24/student_fast_tool_int"
_V2_DIR = REPO_ROOT / "build/S3-T24/student_tool_v2_int"
_V1_DIR = REPO_ROOT / "build/S3-T19/student_tool_int"
if (_FAST_DIR / "stage3.eclipse.json").exists():
    _ACTIVE_IR_DIR = _FAST_DIR
elif (_V2_DIR / "stage3.eclipse.json").exists():
    _ACTIVE_IR_DIR = _V2_DIR
else:
    _ACTIVE_IR_DIR = _V1_DIR
JSON_PATH = _ACTIVE_IR_DIR / "stage3.eclipse.json"
BIN_PATH = _ACTIVE_IR_DIR / "stage3.eclipse.bin"

READ_WEIGHT_ROW_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_uint16,
    ctypes.c_uint16,
    ctypes.POINTER(ctypes.c_int8),
    ctypes.POINTER(ctypes.c_uint8),
)
READ_EMBEDDING_ROW_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_uint16,
    ctypes.POINTER(ctypes.c_int8),
    ctypes.POINTER(ctypes.c_uint16),
)


class Stage3ModelIO(ctypes.Structure):
    _fields_ = [
        ("context", ctypes.c_void_p),
        ("read_weight_row", READ_WEIGHT_ROW_FN),
        ("read_embedding_row", READ_EMBEDDING_ROW_FN),
        ("final_norm_q12", ctypes.POINTER(ctypes.c_int16)),
        ("sigmoid_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("exp_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("dot_row", ctypes.c_void_p),            # optional fast path, NULL on host
        ("read_weight_cols", ctypes.c_void_p),   # optional fast path, NULL on host
        ("sparse_dot_row", ctypes.c_void_p),     # optional fast path, NULL on host
        ("dot_matrix", ctypes.c_void_p),         # optional fast path, NULL on host
        ("sparse_dot_matrix", ctypes.c_void_p),  # optional fast path, NULL on host
    ]


class Stage3ModelState(ctypes.Structure):
    _fields_ = [
        ("gru_state", (ctypes.c_int8 * 160) * 3),
        ("key_cache", (ctypes.c_int8 * 64) * 64),
        ("value_cache", (ctypes.c_int8 * 64) * 64),
        ("seen_tokens", ctypes.c_uint8 * 128),
        ("token_history", ctypes.c_uint16 * 64),
        ("history_length", ctypes.c_uint16),
        ("tanh_q7", ctypes.c_int8 * 256),
        ("initialized", ctypes.c_uint8),
    ]


@pytest.fixture(scope="module")
def stage3_dylib() -> Path:
    if not SRC_PATH.exists():
        pytest.skip("stage3_model.c does not exist")
    DYLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["clang", "-shared", "-fPIC", "-O3", f"-I{HDR_DIR}", str(SRC_PATH), "-o", str(DYLIB_PATH)],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        pytest.fail(f"Failed to compile stage3_model.c: {res.stderr.decode()}")
    return DYLIB_PATH


def test_stage3_model_c_matches_python_integer_reference(stage3_dylib: Path) -> None:
    if not JSON_PATH.exists() or not BIN_PATH.exists():
        pytest.skip("S3-T19 checkpoint not available")

    model = IntegerStage3Model.from_files(JSON_PATH, BIN_PATH)
    lib = ctypes.CDLL(str(stage3_dylib))
    lib.stage3_model_init.argtypes = [ctypes.POINTER(Stage3ModelIO), ctypes.POINTER(Stage3ModelState)]
    lib.stage3_model_init.restype = ctypes.c_int
    lib.stage3_model_step.argtypes = [
        ctypes.POINTER(Stage3ModelIO),
        ctypes.POINTER(Stage3ModelState),
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.stage3_model_step.restype = ctypes.c_int

    def py_read_weight_row(ctx, name_ptr, row, cols, out_ptr, shift_ptr):
        name = name_ptr.decode("utf-8")
        _, tensors = model.p[name]
        shift_ptr[0] = int(tensors["shift"].reshape(-1)[0])
        ctypes.memmove(out_ptr, tensors["weights"][row].tobytes(), cols)
        return 0

    def py_read_embedding_row(ctx, token_id, out_ptr, scale_ptr):
        ctypes.memmove(out_ptr, model.embedding[token_id].tobytes(), model.embedding.shape[1])
        scale_ptr[0] = int(model.embedding_scale[token_id])
        return 0

    c_read_weight = READ_WEIGHT_ROW_FN(py_read_weight_row)
    c_read_emb = READ_EMBEDDING_ROW_FN(py_read_embedding_row)
    final_norm_arr = (ctypes.c_int16 * model.embedding.shape[1])(*model.p["final_norm"][1]["weights"].tolist())
    sig_arr = (ctypes.c_uint8 * 256)(*model.tables["sigmoid_u8"])
    exp_arr = (ctypes.c_uint8 * 256)(*model.tables["exp_u8"])

    io = Stage3ModelIO(
        context=None,
        read_weight_row=c_read_weight,
        read_embedding_row=c_read_emb,
        final_norm_q12=final_norm_arr,
        sigmoid_u8=sig_arr,
        exp_u8=exp_arr,
    )
    state = Stage3ModelState()
    assert lib.stage3_model_init(ctypes.byref(io), ctypes.byref(state)) == 0

    test_tokens = [929, 10, 25, 6, 12]
    py_all_logits = model.forward_sequence(test_tokens)

    for step_idx, tok in enumerate(test_tokens):
        logits_buf = (ctypes.c_int32 * 1024)()
        rc = lib.stage3_model_step(ctypes.byref(io), ctypes.byref(state), tok, logits_buf)
        assert rc == 0
        c_logits = np.array(logits_buf[:], dtype=np.int32)
        py_logits = py_all_logits[step_idx]
        np.testing.assert_array_equal(c_logits, py_logits)


def test_stage3_archive_loader_matches_unpacked_model() -> None:
    loader_src = REPO_ROOT / "calc/infer_stage3_chat/src/stage3_archive_loader.c"
    dylib_archive = REPO_ROOT / "build/libstage3_archive.dylib"
    manifest_path = REPO_ROOT / "build/S3-T21/manifest.json"
    if not loader_src.exists() or not manifest_path.exists():
        pytest.skip("archive loader or S3-T21 artifacts not available")

    res = subprocess.run(
        ["clang", "-shared", "-fPIC", "-O3", f"-I{HDR_DIR}", str(SRC_PATH), str(loader_src), "-o", str(dylib_archive)],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        pytest.fail(f"Failed to compile libstage3_archive.dylib: {res.stderr.decode()}")

    lib = ctypes.CDLL(str(dylib_archive))

    import json

    s3_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    weight_chunks = sum(1 for k in s3_manifest.get("appvars", {}) if k.startswith("S3W"))

    # Keep buffers alive
    chunks = []
    chunk_ptrs = []
    for i in range(weight_chunks):
        data = (REPO_ROOT / f"build/S3-T21/S3W{i:02d}.bin").read_bytes()
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        chunks.append(buf)
        chunk_ptrs.append(ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8)))

    tab_data = (REPO_ROOT / "build/S3-T21/S3TAB.bin").read_bytes()
    tab_buf = (ctypes.c_uint8 * len(tab_data)).from_buffer_copy(tab_data)
    chunks.append(tab_buf)
    chunk_ptrs.append(ctypes.cast(tab_buf, ctypes.POINTER(ctypes.c_uint8)))

    payload_arr = (ctypes.POINTER(ctypes.c_uint8) * (weight_chunks + 1))(*chunk_ptrs)
    lib.stage3_archive_loader_set_payloads.argtypes = [ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))]
    lib.stage3_archive_loader_set_payloads(payload_arr)

    lib.stage3_archive_loader_init.argtypes = [ctypes.POINTER(Stage3ModelIO)]
    lib.stage3_archive_loader_init.restype = ctypes.c_bool
    lib.stage3_model_init.argtypes = [ctypes.POINTER(Stage3ModelIO), ctypes.POINTER(Stage3ModelState)]
    lib.stage3_model_init.restype = ctypes.c_int
    lib.stage3_model_step.argtypes = [
        ctypes.POINTER(Stage3ModelIO),
        ctypes.POINTER(Stage3ModelState),
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.stage3_model_step.restype = ctypes.c_int

    io = Stage3ModelIO()
    assert lib.stage3_archive_loader_init(ctypes.byref(io))

    state = Stage3ModelState()
    assert lib.stage3_model_init(ctypes.byref(io), ctypes.byref(state)) == 0

    from compiler.pack_stage3_model import pack_ir, unpack_ir
    meta = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    blob = BIN_PATH.read_bytes()
    packed_ir, packed_payload = pack_ir(meta, blob, 32)
    unpacked_meta, reconstructed_blob = unpack_ir(packed_ir, packed_payload)
    py_model = IntegerStage3Model(unpacked_meta, reconstructed_blob)

    test_tokens = [929, 10, 25, 6, 12]
    py_all_logits = py_model.forward_sequence(test_tokens)

    for step_idx, tok in enumerate(test_tokens):
        logits_buf = (ctypes.c_int32 * 1024)()
        rc = lib.stage3_model_step(ctypes.byref(io), ctypes.byref(state), tok, logits_buf)
        assert rc == 0
        c_logits = np.array(logits_buf[:], dtype=np.int32)
        py_logits = py_all_logits[step_idx]
        np.testing.assert_array_equal(c_logits, py_logits)

