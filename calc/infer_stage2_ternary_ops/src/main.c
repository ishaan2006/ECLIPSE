/* calc/infer_stage2_ternary_ops/src/main.c
   P5-T01.3.2: program S2LUTOP runs one Stage 2 ternary LUT dense layer (layer0.w1, 256 -> 640) and compares it with
   the host integer reference (golden/stage2_ops, bit-exact).

   Algorithm (same order as run_ternary_linear_with_group_scales_q16 in reference/stage2_ternary_llama_reference.py):
     1. quantize the Q16 input vector to int8 codes with one activation scale (max absolute maps to 127);
     2. for each group of 4 inputs, build the 16-entry subset-sum table of the int8 codes (shared by all outputs);
     3. for each output row, sum table[plus mask] - table[minus mask] over the 64 groups, per 128-input scale block;
        the packed weight byte of a group decodes to both masks through a 256-entry table (2-bit slots, low first);
     4. output = (sum over blocks of block_sum * scale_q88 * activation_scale + 128) >> 8, checked against int32.
   Arithmetic: only table reads, adds and subtracts in the dense loop; one multiply per scale block.

   AppVars (archived, read in place): LTOPIN (256 int32 Q16 input), LTOPW (640 x 64 packed bytes),
   LTOPS (640 x 2 uint16 scales Q8.8), LTOPGO (640 int32 Q16 expected output). Built by make_stage2_ternary_ops_appvars.py.
   Results: lut_mism (mismatching outputs), outs_fnv1a32 (FNV-1a 32 over the produced output bytes),
   act_scale_q16, lut_outputs. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_cycle_timer.h"

_Static_assert(sizeof(long long) == 8, "int64 arithmetic is required");

/* Shape defaults are the 256 -> 640 layer; P4-T11.2.2 builds other shapes with SHAPE_DEFINES (see makefile). */
#ifndef LUT_INPUT_FEATURES
#define LUT_INPUT_FEATURES 256
#endif
#ifndef LUT_OUTPUT_FEATURES
#define LUT_OUTPUT_FEATURES 640
#endif
#define LUT_GROUP_INPUTS 4
#define LUT_GROUPS_PER_ROW (LUT_INPUT_FEATURES / LUT_GROUP_INPUTS)
#define SCALE_BLOCK_INPUTS 128
#define GROUPS_PER_SCALE_BLOCK (SCALE_BLOCK_INPUTS / LUT_GROUP_INPUTS)
#define SCALE_BLOCKS_PER_ROW (LUT_INPUT_FEATURES / SCALE_BLOCK_INPUTS)
#define SUBSET_MASKS (1 << LUT_GROUP_INPUTS)
#define INT8_CODE_MAXIMUM 127

static const volatile uint8_t *input_bytes;
static const volatile uint8_t *weight_bytes;
static const volatile uint8_t *scale_bytes;
static const volatile uint8_t *expected_bytes;

static int32_t input_q16[LUT_INPUT_FEATURES];
static int32_t input_int8[LUT_INPUT_FEATURES];
static int32_t subset_sum_tables[LUT_GROUPS_PER_ROW][SUBSET_MASKS];
#define INVALID_PACKED_BYTE_MARKER 0xFFu
static uint8_t plus_and_minus_masks_by_packed_byte[256]; /* low nibble: plus mask, high nibble: minus mask; 0xFF if invalid */
static int32_t output_q16[LUT_OUTPUT_FEATURES];
#define TIMING_REPETITIONS 31
static uint32_t measured_layer_ticks_32k[TIMING_REPETITIONS];


static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

static uint16_t read_uint16_little_endian(const volatile uint8_t *bytes) {
    return (uint16_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8));
}

static void build_plus_and_minus_mask_table(void) {
    for (unsigned int packed_value = 0; packed_value < 256; packed_value++) {
        unsigned int plus_mask = 0;
        unsigned int minus_mask = 0;
        bool has_invalid_slot = false;
        for (unsigned int slot = 0; slot < LUT_GROUP_INPUTS; slot++) {
            unsigned int slot_value = (packed_value >> (2 * slot)) & 3u;
            if (slot_value == 1u) {
                plus_mask |= 1u << slot;   /* 0b01 = +1 */
            } else if (slot_value == 2u) {
                minus_mask |= 1u << slot;  /* 0b10 = -1 */
            } else if (slot_value == 3u) {
                has_invalid_slot = true;   /* 0b11 never occurs in a valid weight file; checked in the dense loop */
            }
        }
        plus_and_minus_masks_by_packed_byte[packed_value] =
            has_invalid_slot ? (uint8_t)INVALID_PACKED_BYTE_MARKER : (uint8_t)(plus_mask | (minus_mask << 4));
    }
}

/* Returns the real activation scale of one int8 step (Q16 units), 1 for an all-zero vector. Same rule as
   quantize_input_vector_to_int8_q16 in the reference. */
static long long quantize_input_q16_to_int8_codes(void) {
    unsigned long long maximum_absolute = 0;
    for (unsigned int index = 0; index < LUT_INPUT_FEATURES; index++) {
        long long value = input_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        if (absolute > maximum_absolute) {
            maximum_absolute = absolute;
        }
    }
    if (maximum_absolute == 0) {
        for (unsigned int index = 0; index < LUT_INPUT_FEATURES; index++) {
            input_int8[index] = 0;
        }
        return 1;
    }
    for (unsigned int index = 0; index < LUT_INPUT_FEATURES; index++) {
        long long value = input_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        long long magnitude = (long long)((absolute * 127ULL * 2ULL + maximum_absolute) / (2ULL * maximum_absolute));
        if (magnitude > INT8_CODE_MAXIMUM) {
            eclipse_fatal_error("int8 input code exceeds 127", (uint32_t)magnitude);
        }
        input_int8[index] = (int32_t)(value < 0 ? -magnitude : magnitude);
    }
    long long activation_scale_q16 = (long long)((maximum_absolute + 63ULL) / 127ULL);
    return activation_scale_q16 < 1 ? 1 : activation_scale_q16;
}

/* Subset-sum table per group of 4 inputs: table[group][mask] = sum of input_int8 over the bits set in mask. */
static void build_subset_sum_tables(void) {
    for (unsigned int group = 0; group < LUT_GROUPS_PER_ROW; group++) {
        subset_sum_tables[group][0] = 0;
        for (unsigned int mask = 1; mask < SUBSET_MASKS; mask++) {
            unsigned int lowest_set_bit = 0;
            while (((mask >> lowest_set_bit) & 1u) == 0u) {
                lowest_set_bit++;
            }
            subset_sum_tables[group][mask] =
                subset_sum_tables[group][mask & (mask - 1u)] + input_int8[LUT_GROUP_INPUTS * group + lowest_set_bit];
        }
    }
}

static void run_ternary_lut_dense_layer(long long activation_scale_q16) {
    for (unsigned int output_index = 0; output_index < LUT_OUTPUT_FEATURES; output_index++) {
        long long accumulator = 0;
        for (unsigned int scale_block = 0; scale_block < SCALE_BLOCKS_PER_ROW; scale_block++) {
            long long block_sum = 0;
            for (unsigned int group_in_block = 0; group_in_block < GROUPS_PER_SCALE_BLOCK; group_in_block++) {
                unsigned int group = scale_block * GROUPS_PER_SCALE_BLOCK + group_in_block;
                uint8_t masks = plus_and_minus_masks_by_packed_byte[weight_bytes[output_index * LUT_GROUPS_PER_ROW + group]];
                if (masks == INVALID_PACKED_BYTE_MARKER) {
                    eclipse_fatal_error("invalid 2-bit ternary slot 0b11 in LTOPW", output_index * LUT_GROUPS_PER_ROW + group);
                }
                block_sum += subset_sum_tables[group][masks & 0x0Fu] - subset_sum_tables[group][masks >> 4];
            }
            long long scale_q88 = read_uint16_little_endian(scale_bytes + 2 * (output_index * SCALE_BLOCKS_PER_ROW + scale_block));
            accumulator += block_sum * scale_q88;
        }
        long long output_value = (accumulator * activation_scale_q16 + 128) >> 8;
        if (output_value > 2147483647LL || output_value < -2147483647LL - 1LL) {
            eclipse_fatal_error("ternary LUT output exceeds int32", output_index);
        }
        output_q16[output_index] = (int32_t)output_value;
    }
}

/* DUPLICATE_OF: calc/llama_op_test_rope_softmax_silu_kv/src/main.c:fnv1a_32_update_with_int32_little_endian */
static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

/* One full layer from the Q16 input: activation quantization, subset-sum tables, then the dense loop.
   This is the timed region of P6-T02.2 (the plus/minus mask table is built once at start-up, outside it). */
static long long run_whole_lut_layer_from_input_q16(void) {
    long long activation_scale_q16 = quantize_input_q16_to_int8_codes();
    build_subset_sum_tables();
    run_ternary_lut_dense_layer(activation_scale_q16);
    return activation_scale_q16;
}

static void sort_ascending_in_place(uint32_t *values, unsigned int count) {
    for (unsigned int outer = 1; outer < count; outer++) {
        uint32_t current = values[outer];
        unsigned int inner = outer;
        while (inner > 0 && values[inner - 1] > current) {
            values[inner] = values[inner - 1];
            inner--;
        }
        values[inner] = current;
    }
}

int main(void) {
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload("LTOPIN", &input_bytes) || !find_archived_appvar_payload("LTOPW", &weight_bytes) ||
        !find_archived_appvar_payload("LTOPS", &scale_bytes) || !find_archived_appvar_payload("LTOPGO", &expected_bytes)) {
        eclipse_fatal_error("S2LUTOP appvar not found", 0);
        return 1;
    }
    for (unsigned int index = 0; index < LUT_INPUT_FEATURES; index++) {
        input_q16[index] = read_int32_little_endian(input_bytes + 4 * index);
    }
    build_plus_and_minus_mask_table();
    long long activation_scale_q16 = run_whole_lut_layer_from_input_q16();
    /* Timing: one untimed warm-up run, then 31 timed runs. Output of the first run is the one checked above. */
    run_whole_lut_layer_from_input_q16();
    for (unsigned int repetition_index = 0; repetition_index < TIMING_REPETITIONS; repetition_index++) {
        start_32k_tick_timer_on_timer_2();
        run_whole_lut_layer_from_input_q16();
        measured_layer_ticks_32k[repetition_index] = read_32k_tick_timer_on_timer_2();
    }
    sort_ascending_in_place(measured_layer_ticks_32k, TIMING_REPETITIONS);

    unsigned int mismatches = 0;
    uint32_t outputs_hash = 0x811C9DC5u;
    for (unsigned int index = 0; index < LUT_OUTPUT_FEATURES; index++) {
        if (output_q16[index] != read_int32_little_endian(expected_bytes + 4 * index)) {
            mismatches++;
        }
        outputs_hash = fnv1a_32_update_with_int32_little_endian(outputs_hash, output_q16[index]);
    }
    eclipse_result_block_record("lut_outputs", LUT_OUTPUT_FEATURES);
    eclipse_result_block_record("timing_reps", TIMING_REPETITIONS);
    eclipse_result_block_record("tick_32k_min", measured_layer_ticks_32k[0]);
    eclipse_result_block_record("tick_32k_med", measured_layer_ticks_32k[TIMING_REPETITIONS / 2]);
    eclipse_result_block_record("tick_32k_max", measured_layer_ticks_32k[TIMING_REPETITIONS - 1]);
    eclipse_result_block_record("act_scale_q16", (uint32_t)activation_scale_q16);
    eclipse_result_block_record("lut_mism", mismatches);
    eclipse_result_block_record("outs_fnv1a32", outputs_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
