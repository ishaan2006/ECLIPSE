#!/usr/bin/env bash
# P4-T11.2.2: build the LUT (S2LUTOP source) and INT8 row-scale (I8ROWS source) programs for shapes A, B and C.
# Each build removes its object folder and binary first: the CEdev build target depends only on bin/<NAME>.8xp,
# and object files are not keyed by shape (same lesson as E009 and E010).
set -euo pipefail
REPOSITORY_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export PATH="$REPOSITORY_ROOT/CEdev/bin:$PATH"

build_program() {
    local source_directory="$1" program_name="$2" shape_defines="$3"
    rm -rf "$REPOSITORY_ROOT/$source_directory/obj" "$REPOSITORY_ROOT/$source_directory/bin/$program_name".*
    make -C "$REPOSITORY_ROOT/$source_directory" NAME="$program_name" SHAPE_DEFINES="$shape_defines"
}

build_program calc/infer_stage2_ternary_ops LUTA "-DLUT_INPUT_FEATURES=256 -DLUT_OUTPUT_FEATURES=256"
build_program calc/infer_stage2_ternary_ops LUTB "-DLUT_INPUT_FEATURES=640 -DLUT_OUTPUT_FEATURES=256"
build_program calc/infer_stage2_ternary_ops LUTC "-DLUT_INPUT_FEATURES=256 -DLUT_OUTPUT_FEATURES=64"
build_program calc/infer_int8_row_scale_layer I8RA "-DINPUT_FEATURES=256 -DOUTPUT_FEATURES=256 -DROWS_PER_WEIGHT_APPVAR=64"
build_program calc/infer_int8_row_scale_layer I8RB "-DINPUT_FEATURES=640 -DOUTPUT_FEATURES=256 -DROWS_PER_WEIGHT_APPVAR=64"
build_program calc/infer_int8_row_scale_layer I8RC "-DINPUT_FEATURES=256 -DOUTPUT_FEATURES=64 -DROWS_PER_WEIGHT_APPVAR=64"
echo "built LUTA LUTB LUTC I8RA I8RB I8RC"
