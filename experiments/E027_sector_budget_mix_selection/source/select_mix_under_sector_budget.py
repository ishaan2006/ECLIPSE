"""P4-T11.5.2 (E027): choose the INT8 matrices of the Stage 2 mix under the archive limit measured in E026.

Limit: 42 usable 64 KB sectors; each .8xv (payload + 76 header bytes) must lie inside one sector; send order = name
order (E026 analysis.py, count_sectors_next_fit). Ticks are the E024 CEmu-standin-rom medians per matrix shape.

Rule (SIMPLE_FIRST): greedy by ticks saved per extra byte; a matrix joins the INT8 set only if the whole set still
packs into 42 sectors. The sanity check reproduces the E024 31-matrix set at 66 sectors, as the earlier analysis did.

Outputs: experiments/E027_sector_budget_mix_selection/selection.json (labels: ticks CEmu-standin-rom, total ESTIMATE).
Run from the repository root:
    PYTHONPATH=$PWD .venv/bin/python experiments/E027_sector_budget_mix_selection/source/select_mix_under_sector_budget.py
"""

import json
from pathlib import Path

from compiler.pack_stage2_ir_into_appvars import TERNARY_SLOT_NAMES
from compiler.pack_stage2_mixed_into_appvars import MAXIMUM_CHUNKS_PER_MATRIX, int8_chunk_name, rows_per_int8_chunk
from experiments.E024_budget_constrained_kernel_choice.source.select_mix_with_measured_ticks import (
    build_matrices,
    read_measured_median_ticks_by_variant,
)
from tools.archive_sector_model import count_sectors_next_fit

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TERNARY_BASE_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4"
MIX_MANIFEST_PATH = REPOSITORY_ROOT / "build/P4-T11.4.2/manifest.json"
E024_SELECTION_PATH = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice/selection_with_measured_ticks.json"
OUTPUT_PATH = REPOSITORY_ROOT / "experiments/E027_sector_budget_mix_selection/selection.json"
CHUNK_HEADER_BYTES = 76  # measured: build/P4-T11.4.2/ECI000.8xv minus ECI000.bin
INT8_CHUNK_MAGIC_BYTES = 4
INT8_ROW_SCALE_AND_SUM_BYTES = 8
SECTOR_LIMIT = 42
ENTIRE_TERNARY_SET_SECTORS = 27  # build/P5-T01.4, all-ternary (S2FWD), count_sectors_next_fit in name order


def matrix_index_of(layer_index: int, slot_name: str) -> int:
    return 7 * layer_index + TERNARY_SLOT_NAMES.index(slot_name)


def int8_chunk_appvar_sizes(matrix_index: int, input_features: int, output_features: int) -> dict[str, int]:
    """Analytic .8xv sizes of the row chunks of one INT8 matrix (same rule as the packer)."""
    rows_per_chunk = rows_per_int8_chunk(input_features, output_features)
    sizes = {}
    for chunk_index, first_row in enumerate(range(0, output_features, rows_per_chunk)):
        rows = min(rows_per_chunk, output_features - first_row)
        payload = INT8_CHUNK_MAGIC_BYTES + rows * (input_features + INT8_ROW_SCALE_AND_SUM_BYTES)
        sizes[int8_chunk_name(matrix_index, chunk_index)] = payload + CHUNK_HEADER_BYTES
    if len(sizes) > MAXIMUM_CHUNKS_PER_MATRIX:
        raise ValueError(f"matrix {matrix_index} needs {len(sizes)} chunks")
    return sizes


def file_sizes_by_name_for_int8_set(selected: frozenset, ternary_names: list[str], ternary_sizes: dict[str, int],
                                    shapes: dict[int, tuple[int, int]]) -> dict[str, int]:
    files = {name: size for name, size in ternary_sizes.items()}
    for matrix_index in sorted(selected):
        files.pop(ternary_names[matrix_index], None)
        input_features, output_features = shapes[matrix_index]
        files.update(int8_chunk_appvar_sizes(matrix_index, input_features, output_features))
    return files


def sectors_for_files_in_name_order(files_by_name: dict[str, int]) -> int:
    return count_sectors_next_fit([files_by_name[name] for name in sorted(files_by_name)], overhead_bytes=0)


def main() -> None:
    measured = read_measured_median_ticks_by_variant()
    matrices = build_matrices(measured)
    manifest = json.loads(MIX_MANIFEST_PATH.read_text())
    ternary_names = manifest["layout"]["matrix_names"]
    ternary_sizes = {path.stem: path.stat().st_size for path in TERNARY_BASE_DIRECTORY.glob("*.8xv")}
    if not all(name in ternary_sizes for name in ternary_names):
        raise ValueError("build/P5-T01.4 lacks some ternary matrix AppVars")
    shapes = {}
    index_of_name = {}
    for matrix in matrices:
        layer_index = int(matrix["matrix_name"].split("_")[0][len("layer"):])
        slot_name = matrix["matrix_name"].split("_", 1)[1]
        index = matrix_index_of(layer_index, slot_name)
        shapes[index] = (matrix["number_of_inputs"], matrix["number_of_outputs"])
        index_of_name[matrix["matrix_name"]] = index
    ternary_only_sizes = file_sizes_by_name_for_int8_set(frozenset(), ternary_names, ternary_sizes, shapes)
    if sectors_for_files_in_name_order(ternary_only_sizes) != ENTIRE_TERNARY_SET_SECTORS:
        raise ValueError("all-ternary sector count changed; re-check E026 before selecting")

    e024_selection = json.loads(E024_SELECTION_PATH.read_text())
    e024_indices = frozenset(index_of_name[name] for name in e024_selection["int8_matrices_in_mix"])
    e024_sectors = sectors_for_files_in_name_order(
        file_sizes_by_name_for_int8_set(e024_indices, ternary_names, ternary_sizes, shapes))
    if e024_sectors != 66:
        raise ValueError(f"sanity check failed: E024 set packs into {e024_sectors} sectors, expected 66")

    lut_total_ticks = sum(matrix["ternary_lut_ticks"] for matrix in matrices)
    candidates = sorted(matrices, key=lambda matrix: -(matrix["ternary_lut_ticks"] - matrix["int8_ticks"])
                        / (matrix["int8_row_scale_bytes"] - matrix["ternary_lut_bytes"]))
    selected: frozenset = frozenset()
    for matrix in candidates:
        trial = selected | {index_of_name[matrix["matrix_name"]]}
        if sectors_for_files_in_name_order(file_sizes_by_name_for_int8_set(trial, ternary_names, ternary_sizes, shapes)) <= SECTOR_LIMIT:
            selected = trial
    selected_names = sorted(name for name, index in index_of_name.items() if index in selected)
    chosen_sectors = sectors_for_files_in_name_order(
        file_sizes_by_name_for_int8_set(selected, ternary_names, ternary_sizes, shapes))
    mix_ticks = sum(matrix["int8_ticks"] if index_of_name[matrix["matrix_name"]] in selected else matrix["ternary_lut_ticks"]
                    for matrix in matrices)
    result = {
        "experiment": "E027", "task": "P4-T11.5.2", "archive_limit_sectors": SECTOR_LIMIT,
        "labels": {"ticks": "CEmu-standin-rom", "per_token_total": "ESTIMATE"},
        "int8_matrices": selected_names, "int8_matrix_count": len(selected_names),
        "int8_mac_share": round(sum(matrix["macs_per_token"] for matrix in matrices
                                    if index_of_name[matrix["matrix_name"]] in selected)
                                / sum(matrix["macs_per_token"] for matrix in matrices), 4),
        "sectors_used_model": chosen_sectors,
        "lut_only_ticks_per_token_sum": lut_total_ticks, "mix_ticks_per_token_sum": mix_ticks,
        "mix_over_lut_only_ticks_ratio": round(mix_ticks / lut_total_ticks, 4),
    }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
