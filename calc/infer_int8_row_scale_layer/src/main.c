/* calc/infer_int8_row_scale_layer/src/main.c
   P4-T11.2.1: program I8ROWS runs one INT8 dense layer, 256 -> 640, with ONE Q24 scale per output row. It is the
   like-for-like partner of S2LUTOP: same Q16 input (LTOPIN), same activation quantization, same 64-bit requantization
   to Q16. The only difference is the weight format (int8 per row against 2-bit ternary codes with Q8.8 per 128 inputs).

   Algorithm (host golden: experiments/E024.../source/make_int8_row_scale_layer_appvars.py):
     1. quantize the Q16 input to int8 codes with one activation scale (same rule as S2LUTOP);
     2. activation_uint8 = code + 128 (zero-point trick); sum_activation_uint8 once per layer;
     3. per output row: the MLT dot product of (code + 128) with activation_uint8, in chunks of 128 inputs so that each
        chunk sum fits in 24 bits (128 * 255 * 255 < 2^24); total in 64 bits;
        accumulator = total - 128 * (sum_activation_uint8 + sum_of_row_codes) = sum(code * activation_code);
     4. output = (accumulator * row_scale_q24 * activation_scale_q16 + 2^23) >> 24, checked against int32.

   AppVars (archived, read in place): LTOPIN (256 int32 Q16 input), I8RW00..03 (640 rows of 256 uint8 = code + 128),
   I8RSUM (640 int32 sums of codes per row), I8RS (640 uint32 row scales Q24), I8RGO (640 int32 expected output).
   Timed region: the whole layer from the Q16 input. One untimed warm-up run, then 31 timed runs with the 32 kHz timer.
   Results: i8r_mism (outputs that differ from I8RGO), i8r_fnv (FNV-1a 32 over the outputs), tick_32k_min/med/max,
   act_scale_q16, timing_reps. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

_Static_assert(sizeof(int) == 3, "the MLT dot product returns 24-bit sums (eZ80 ADL mode)");
_Static_assert(sizeof(long long) == 8, "the requantization product needs 64 bits");

/* Shape defaults are the 256 -> 640 layer; P4-T11.2.2 builds other shapes with SHAPE_DEFINES (see makefile). */
#ifndef INPUT_FEATURES
#define INPUT_FEATURES 256
#endif
#ifndef OUTPUT_FEATURES
#define OUTPUT_FEATURES 640
#endif
#ifndef ROWS_PER_WEIGHT_APPVAR
#define ROWS_PER_WEIGHT_APPVAR 160
#endif
#define DOT_CHUNK_INPUTS 128
#define CHUNKS_PER_ROW (INPUT_FEATURES / DOT_CHUNK_INPUTS)
#define WEIGHT_APPVAR_COUNT (OUTPUT_FEATURES / ROWS_PER_WEIGHT_APPVAR)
#define WEIGHT_APPVAR_NAME_SLOTS 10
#define ZERO_POINT 128
#define ROW_SCALE_FRACTION_BITS 24
#define INT8_CODE_MAXIMUM 127
#define TIMING_REPETITIONS 31
/* A 128-input chunk of uint8 products sums to at most 128 * 255 * 255 = 8,323,200, which is below 2^24. */
_Static_assert(DOT_CHUNK_INPUTS * 255L * 255L < 16777216L, "chunk sum must fit the 24-bit MLT accumulator");

/* Set by the MLT assembly (asm/dot_row_mlt.s reads these names). */
const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);

static const volatile uint8_t *input_bytes;
static const volatile uint8_t *row_code_sum_bytes;
static const volatile uint8_t *row_scale_bytes;
static const volatile uint8_t *expected_bytes;
static const volatile uint8_t *weight_appvar_bytes[WEIGHT_APPVAR_COUNT];
static const char *const weight_appvar_names[WEIGHT_APPVAR_NAME_SLOTS] = {
    "I8RW00", "I8RW01", "I8RW02", "I8RW03", "I8RW04", "I8RW05", "I8RW06", "I8RW07", "I8RW08", "I8RW09"};

static int32_t input_q16[INPUT_FEATURES];
static int32_t input_int8[INPUT_FEATURES];
static uint8_t activation_uint8[INPUT_FEATURES];
static int32_t output_q16[OUTPUT_FEATURES];
static uint32_t measured_layer_ticks_32k[TIMING_REPETITIONS];
static volatile int timed_sink;

static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

static uint32_t read_uint32_little_endian(const volatile uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

/* DUPLICATE_OF: calc/infer_stage2_ternary_ops/src/main.c:quantize_input_q16_to_int8_codes (same rule, same output) */
static long long quantize_input_q16_to_int8_codes(void) {
    unsigned long long maximum_absolute = 0;
    for (unsigned int index = 0; index < INPUT_FEATURES; index++) {
        long long value = input_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        if (absolute > maximum_absolute) {
            maximum_absolute = absolute;
        }
    }
    if (maximum_absolute == 0) {
        for (unsigned int index = 0; index < INPUT_FEATURES; index++) {
            input_int8[index] = 0;
        }
        return 1;
    }
    for (unsigned int index = 0; index < INPUT_FEATURES; index++) {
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

static const uint8_t *weight_row_pointer(unsigned int output_index) {
    unsigned int appvar_index = output_index / ROWS_PER_WEIGHT_APPVAR;
    unsigned int row_within_appvar = output_index % ROWS_PER_WEIGHT_APPVAR;
    return (const uint8_t *)weight_appvar_bytes[appvar_index] + (unsigned long)row_within_appvar * INPUT_FEATURES;
}

static void run_whole_int8_row_scale_layer_from_input_q16(void) {
    long long activation_scale_q16 = quantize_input_q16_to_int8_codes();
    unsigned long long activation_uint8_sum = 0;
    for (unsigned int input_index = 0; input_index < INPUT_FEATURES; input_index++) {
        activation_uint8[input_index] = (uint8_t)(input_int8[input_index] + ZERO_POINT);
        activation_uint8_sum += activation_uint8[input_index];
    }
    for (unsigned int output_index = 0; output_index < OUTPUT_FEATURES; output_index++) {
        unsigned long long unsigned_product_total = 0;
        for (unsigned int chunk_index = 0; chunk_index < CHUNKS_PER_ROW; chunk_index++) {
            mlt_row_pointer = weight_row_pointer(output_index) + chunk_index * DOT_CHUNK_INPUTS;
            mlt_activation_pointer = activation_uint8 + chunk_index * DOT_CHUNK_INPUTS;
            mlt_element_count = DOT_CHUNK_INPUTS;
            unsigned_product_total += dot_row_mlt_sum();
        }
        long long row_code_sum = read_int32_little_endian(row_code_sum_bytes + 4 * output_index);
        long long accumulator = (long long)unsigned_product_total -
                                (long long)ZERO_POINT * ((long long)activation_uint8_sum + row_code_sum);
        long long row_scale_q24 = read_uint32_little_endian(row_scale_bytes + 4 * output_index);
        long long output_value = (accumulator * row_scale_q24 * activation_scale_q16 + (1LL << (ROW_SCALE_FRACTION_BITS - 1)))
                                 >> ROW_SCALE_FRACTION_BITS;
        if (output_value > 2147483647LL || output_value < -2147483647LL - 1LL) {
            eclipse_fatal_error("INT8 row scale output exceeds int32", output_index);
        }
        output_q16[output_index] = (int32_t)output_value;
    }
    timed_sink = output_q16[0];
}

/* DUPLICATE_OF: calc/infer_stage2_ternary_ops/src/main.c:fnv1a_32_update_with_int32_little_endian */
static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

/* DUPLICATE_OF: calc/infer_stage2_ternary_ops/src/main.c:sort_ascending_in_place */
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
    if (!find_archived_appvar_payload("LTOPIN", &input_bytes) || !find_archived_appvar_payload("I8RSUM", &row_code_sum_bytes) ||
        !find_archived_appvar_payload("I8RS", &row_scale_bytes) || !find_archived_appvar_payload("I8RGO", &expected_bytes)) {
        eclipse_fatal_error("I8ROWS appvar not found", 0);
        return 1;
    }
    for (unsigned int appvar_index = 0; appvar_index < WEIGHT_APPVAR_COUNT; appvar_index++) {
        if (!find_archived_appvar_payload(weight_appvar_names[appvar_index], &weight_appvar_bytes[appvar_index])) {
            eclipse_fatal_error("I8RW appvar not found", appvar_index);
            return 1;
        }
    }
    for (unsigned int input_index = 0; input_index < INPUT_FEATURES; input_index++) {
        input_q16[input_index] = read_int32_little_endian(input_bytes + 4 * input_index);
    }

    /* Timing: one untimed warm-up run, then 31 timed runs. The output of the first run is the one checked below. */
    run_whole_int8_row_scale_layer_from_input_q16();
    unsigned int output_mismatch_count = 0;
    uint32_t outputs_hash = 0x811C9DC5u;
    for (unsigned int output_index = 0; output_index < OUTPUT_FEATURES; output_index++) {
        if (output_q16[output_index] != read_int32_little_endian(expected_bytes + 4 * output_index)) {
            output_mismatch_count++;
        }
        outputs_hash = fnv1a_32_update_with_int32_little_endian(outputs_hash, output_q16[output_index]);
    }
    run_whole_int8_row_scale_layer_from_input_q16();
    for (unsigned int repetition_index = 0; repetition_index < TIMING_REPETITIONS; repetition_index++) {
        start_32k_tick_timer_on_timer_2();
        run_whole_int8_row_scale_layer_from_input_q16();
        measured_layer_ticks_32k[repetition_index] = read_32k_tick_timer_on_timer_2();
    }
    sort_ascending_in_place(measured_layer_ticks_32k, TIMING_REPETITIONS);

    eclipse_result_block_record("timing_reps", TIMING_REPETITIONS);
    eclipse_result_block_record("tick_32k_min", measured_layer_ticks_32k[0]);
    eclipse_result_block_record("tick_32k_med", measured_layer_ticks_32k[TIMING_REPETITIONS / 2]);
    eclipse_result_block_record("tick_32k_max", measured_layer_ticks_32k[TIMING_REPETITIONS - 1]);
    eclipse_result_block_record("i8r_mism", output_mismatch_count);
    eclipse_result_block_record("i8r_fnv", outputs_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
