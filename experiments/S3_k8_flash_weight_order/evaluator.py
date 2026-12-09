"""Evaluator for S3-K8: Order and sector-packing of Stage 3 weights in flash (real OS 5.8.2 ROM)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import struct
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.archive_sector_model import count_sectors_next_fit
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES, convert_raw_bytes_to_archived_appvar
from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

REAL_ROM_PATH = REPO_ROOT / "eclipse_private" / "calculator.rom"
ARTIFICE_STATE_PATH = REPO_ROOT / "eclipse_private" / "cemu_state_headless_artifice.ce"

MODEL_JSON = REPO_ROOT / "build" / "S3-T20" / "stage3_t17_integer" / "stage3.eclipse.json"
MODEL_BIN = REPO_ROOT / "build" / "S3-T20" / "stage3_t17_integer" / "stage3.eclipse.bin"
K8_8XP = REPO_ROOT / "calc" / "k8_flash_bench" / "bin" / "K8FLASH.8xp"

EXEC_LAYER_ORDER = [
    "token_embedding",
    "sequence_mixers.0.gate_proj",
    "sequence_mixers.0.cand_proj",
    "mlps.0.router",
    "mlps.0.up.0",
    "mlps.0.down.0",
    "sequence_mixers.1.gate_proj",
    "sequence_mixers.1.cand_proj",
    "mlps.1.router",
    "mlps.1.up.0",
    "mlps.1.down.0",
    "sequence_mixers.3.q_proj",
    "sequence_mixers.3.k_proj",
    "sequence_mixers.3.v_proj",
    "sequence_mixers.3.o_proj",
    "final_norm",
    "class_head",
    "copy_gate",
]

SEED_TICKS = 184398.0  # Measured seed on OS 5.8.2 Python ROM [CEmu-ti84ce-os5.8.2]


def _load_workload() -> tuple[list[dict], int]:
    meta = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    blob = MODEL_BIN.read_bytes()
    exec_rank = {name: i for i, name in enumerate(EXEC_LAYER_ORDER)}

    # Keep original stage3.eclipse.json (alphabetical) order for input tensors
    selected = []
    for layer in meta["layers"]:
        lname = layer["layer_name"]
        if lname not in exec_rank:
            continue
        for t in layer["tensors"]:
            off = t["blob_offset_bytes"]
            length = t["blob_length_bytes"]
            if lname == "token_embedding":
                length = min(length, 16384)
            selected.append({
                "name": f"{lname}.{t['tensor_name']}",
                "layer_rank": exec_rank[lname],
                "tensor_sub": 0 if t["tensor_name"] == "weights" else 1,
                "data": blob[off : off + length],
            })

    # Assign contiguous exec_order (0..N-1)
    by_exec = sorted(range(len(selected)), key=lambda idx: (selected[idx]["layer_rank"], selected[idx]["tensor_sub"]))
    exec_order_map = {orig_idx: eo for eo, orig_idx in enumerate(by_exec)}

    tensors = []
    for idx, item in enumerate(selected):
        tensors.append({
            "id": idx,
            "name": item["name"],
            "exec_order": exec_order_map[idx],
            "data": item["data"],
        })

    # Compute exact expected 24-bit polynomial checksum in exec_order (matches C: unsigned int h = (h << 5) - h + byte)
    h = 0x811C9D
    for t in sorted(tensors, key=lambda x: x["exec_order"]):
        for b in t["data"]:
            h = ((h * 31) + b) & 0xFFFFFF

    return tensors, h


def _verify_and_build_manifest(tensors: list[dict], appvars: list[dict], read_plan: list[dict]) -> bytes:
    if not (1 <= len(appvars) <= 64):
        raise ValueError(f"appvars count {len(appvars)} must be in [1, 64]")
    if not (1 <= len(read_plan) <= 512):
        raise ValueError(f"read_plan length {len(read_plan)} must be in [1, 512]")

    seen_names = set()
    for av in appvars:
        name = av["name"]
        data = av["data"]
        if not isinstance(name, str) or not (1 <= len(name) <= 8) or name == "E8MAN":
            raise ValueError(f"invalid appvar name: {name!r}")
        if name in seen_names:
            raise ValueError(f"duplicate appvar name: {name!r}")
        seen_names.add(name)
        if not isinstance(data, (bytes, bytearray)) or not (1 <= len(data) <= MAXIMUM_APPVAR_PAYLOAD_BYTES):
            raise ValueError(f"appvar {name} size {len(data)} out of [1, {MAXIMUM_APPVAR_PAYLOAD_BYTES}]")

    by_id = {t["id"]: t for t in tensors}
    expected_eo_seq = [t["id"] for t in sorted(tensors, key=lambda x: x["exec_order"])]
    reloaded: dict[int, bytearray] = {t["id"]: bytearray() for t in tensors}
    seen_eo_ids: list[int] = []

    for seg in read_plan:
        tid = seg["tensor_id"]
        av_idx = seg["appvar_idx"]
        off = seg["offset"]
        length = seg["length"]
        if tid not in by_id:
            raise ValueError(f"unknown tensor_id {tid}")
        if not (0 <= av_idx < len(appvars)):
            raise ValueError(f"invalid appvar_idx {av_idx}")
        av_data = appvars[av_idx]["data"]
        if off < 0 or length <= 0 or off + length > len(av_data):
            raise ValueError(f"segment out of bounds: av={av_idx} off={off} len={length} av_len={len(av_data)}")
        if not seen_eo_ids or seen_eo_ids[-1] != tid:
            seen_eo_ids.append(tid)
        reloaded[tid].extend(av_data[off : off + length])

    if seen_eo_ids != expected_eo_seq:
        raise ValueError("read_plan tensor order does not match exec_order")

    for tid, t in by_id.items():
        if bytes(reloaded[tid]) != t["data"]:
            raise ValueError(f"reload byte mismatch for tensor {tid} ({t['name']})")

    # Build binary E8MAN manifest
    buf = bytearray()
    buf.extend(struct.pack("<H", len(appvars)))
    for av in appvars:
        name_b = av["name"].encode("ascii")
        buf.extend(name_b + b"\x00" * (9 - len(name_b)))
    buf.extend(struct.pack("<H", len(read_plan)))
    for seg in read_plan:
        buf.extend(struct.pack("<BHH", seg["appvar_idx"], seg["offset"], seg["length"]))
    return bytes(buf)


def evaluate(program_path: str) -> dict:
    work_dir = REPO_ROOT / "build" / "S3_k8_flash_weight_order" / f"eval_{os.getpid()}"
    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        spec = importlib.util.spec_from_file_location("candidate_k8", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tensors, expected_checksum = _load_workload()
        appvars, read_plan = mod.pack_weights_for_flash(tensors)
        manifest_bytes = _verify_and_build_manifest(tensors, appvars, read_plan)

        # Estimate flash sectors with archive_sector_model.py (18-byte TI-OS archive var header)
        sectors_used = count_sectors_next_fit([len(av["data"]) + 18 for av in appvars])

        archive_paths = []
        for av in appvars:
            p = convert_raw_bytes_to_archived_appvar(bytes(av["data"]), av["name"], work_dir)
            archive_paths.append(p)
        man_path = convert_raw_bytes_to_archived_appvar(manifest_bytes, "E8MAN", work_dir)
        archive_paths.append(man_path)

        res = run_calculator_program_in_cemu(
            REAL_ROM_PATH,
            [K8_8XP],
            "prgm,delay:300,enter,delay:300,enter,delay:5000,enter,delay:2000,enter",
            work_directory=work_dir,
            rom_label="CEmu-ti84ce-os5.8.2",
            max_emulated_milliseconds=30000,
            archive_files_to_send=archive_paths,
            state_path=ARTIFICE_STATE_PATH,
        )

        m = res["entries"]
        k8_ticks = int(m["k8_ticks"])
        k8_checksum = int(m["k8_checksum"])
        checksum_ok = 1.0 if k8_checksum == expected_checksum else 0.0
        base_ticks = SEED_TICKS if SEED_TICKS is not None else float(k8_ticks)
        speedup = (base_ticks / max(float(k8_ticks), 1.0)) if checksum_ok == 1.0 else 0.0

        return {
            "combined_score": float(speedup),
            "reload_ok": 1.0,
            "checksum_ok": float(checksum_ok),
            "k8_ticks": float(k8_ticks),
            "sectors_used": float(sectors_used),
            "num_appvars": float(len(appvars)),
            "num_segs": float(len(read_plan)),
            "artifacts": {
                "rom_label": "CEmu-ti84ce-os5.8.2",
                "k8_ticks": k8_ticks,
                "k8_ms": round(k8_ticks / 32.768, 2),
                "sectors_used": sectors_used,
                "num_appvars": len(appvars),
                "num_segs": len(read_plan),
                "checksum_ok": checksum_ok == 1.0,
                "speedup": round(speedup, 4),
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "combined_score": 0.0,
            "reload_ok": 0.0,
            "checksum_ok": 0.0,
            "error": str(exc),
            "artifacts": {"traceback": traceback.format_exc()},
        }
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    print(json.dumps(evaluate(str(Path(__file__).with_name("initial_program.py"))), indent=2))
