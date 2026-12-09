"""Seed for S3-K8: Order and sector-packing of Stage 3 weights in TI-84 Plus CE flash."""
from __future__ import annotations

# EVOLVE-BLOCK-START
# convbin rejected 65512-byte payloads (exit 255), so stay below its real limit.
# Raise toward the largest size that converts cleanly once it is measured.
MAX_APPVAR_BYTES = 65000


def pack_weights_for_flash(tensors: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pack Stage 3 tensors into archived AppVars and emit the execution-order read plan.

    Args:
        tensors: list of dicts, each with:
            - "id": int (0..N-1)
            - "name": str (e.g. "mlps.0.up.0.weights")
            - "exec_order": int (0..N-1, order read during one token forward pass)
            - "data": bytes (raw weight/shift bytes)

    Returns:
        appvars: list of {"name": str (<=8 chars, e.g. "E8W00"), "data": bytes (1..65512)}
        read_plan: list of {"tensor_id": int, "appvar_idx": int, "offset": int, "length": int}
            ordered by tensor["exec_order"] (contiguous segments per tensor_id).
    """
    # Lay tensors out in execution order so the read plan is one forward sweep
    # (E8W00 -> E8W01 -> ...) with no backwards AppVar jumps.
    chunk_limit = MAX_APPVAR_BYTES
    blob = bytearray()
    spans_by_id: dict[int, tuple[int, int]] = {}
    for t in sorted(tensors, key=lambda x: x["exec_order"]):
        start = len(blob)
        blob.extend(t["data"])
        spans_by_id[t["id"]] = (start, len(t["data"]))

    appvars: list[dict] = []
    for i in range(0, len(blob), chunk_limit):
        idx = len(appvars)
        appvars.append({
            "name": f"E8W{idx:02d}",
            "data": bytes(blob[i : i + chunk_limit]),
        })

    read_plan: list[dict] = []
    for t in sorted(tensors, key=lambda x: x["exec_order"]):
        start, length = spans_by_id[t["id"]]
        rem = length
        pos = start
        while rem > 0:
            av_idx = pos // chunk_limit
            av_off = pos % chunk_limit
            take = min(rem, len(appvars[av_idx]["data"]) - av_off)
            read_plan.append({
                "tensor_id": t["id"],
                "appvar_idx": av_idx,
                "offset": av_off,
                "length": take,
            })
            pos += take
            rem -= take

    return appvars, read_plan


# EVOLVE-BLOCK-END
