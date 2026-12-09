/* calc/infer_zero_point_mlt_layer/src/main.c
   P6-T02.3: the INT8 zero-point dense layer with the MLT assembly dot product, 256 -> 640, on the same codes and
   activations as program S2LUTOP (build/P6-T02.1, written by experiments/E023_ternary_lut_vs_int8_cycles/source).

   AppVars (archived, read in place): ZPX (256 uint8 activations = code_activation + 128), ZPW00..ZPW03
   (160 rows x 256 uint8 weights each = ternary code + 128), ZPGO (640 little-endian int32 expected accumulators).

   Accumulator for one row: sum(weight_uint8 * activation_uint8) - 128 * sum(activation_uint8), which equals
   sum(ternary_code * activation_uint8) (zero-point trick, E006 rung 2).

   Timed region (P6-T02.3): the sum of the activations plus all 640 row dot products, the same work as one layer call.
   One untimed warm-up run, then 31 timed runs with the 32 kHz tick timer (same timer as S2LUTOP).
   Results: zpm_mism (accumulators that differ from ZPGO), zpm_fnv (FNV-1a 32 over the accumulators),
   tick_32k_min/med/max (ticks of 1/32768 s), timing_reps. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

_Static_assert(sizeof(int) == 3, "the accumulator bound needs a 3-byte int (eZ80 ADL mode)");
_Static_assert(sizeof(long) == 4, "the expected accumulators are 32-bit");

#define INPUT_FEATURES 256
#define OUTPUT_FEATURES 640
#define ROWS_PER_WEIGHT_APPVAR 160
#define WEIGHT_APPVAR_COUNT (OUTPUT_FEATURES / ROWS_PER_WEIGHT_APPVAR)
#define ZERO_POINT 128u
#define TIMING_REPETITIONS 31

/* Set by the MLT assembly (asm/dot_row_mlt.s reads these names). */
const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);

static const volatile uint8_t *activation_bytes;
static const volatile uint8_t *expected_accumulator_bytes;
static const volatile uint8_t *weight_appvar_bytes[WEIGHT_APPVAR_COUNT];
static const char *const weight_appvar_names[WEIGHT_APPVAR_COUNT] = {"ZPW00", "ZPW01", "ZPW02", "ZPW03"};

static uint8_t activation_uint8[INPUT_FEATURES];
static int accumulators[OUTPUT_FEATURES];
static uint32_t measured_layer_ticks_32k[TIMING_REPETITIONS];
static volatile int timed_sink;

static unsigned int sum_of_uint8_activations(void) {
    unsigned int activation_sum = 0;
    for (unsigned int input_index = 0; input_index < INPUT_FEATURES; input_index++) {
        activation_sum += activation_uint8[input_index];
    }
    return activation_sum;
}

static const uint8_t *weight_row_pointer(unsigned int output_index) {
    unsigned int appvar_index = output_index / ROWS_PER_WEIGHT_APPVAR;
    unsigned int row_within_appvar = output_index % ROWS_PER_WEIGHT_APPVAR;
    return (const uint8_t *)weight_appvar_bytes[appvar_index] + (unsigned long)row_within_appvar * INPUT_FEATURES;
}

static void run_whole_zero_point_mlt_layer(void) {
    const unsigned int activation_sum = sum_of_uint8_activations();
    for (unsigned int output_index = 0; output_index < OUTPUT_FEATURES; output_index++) {
        mlt_row_pointer = weight_row_pointer(output_index);
        mlt_activation_pointer = activation_uint8;
        mlt_element_count = INPUT_FEATURES;
        unsigned int unsigned_product_sum = dot_row_mlt_sum();
        accumulators[output_index] = (int)(unsigned int)(unsigned_product_sum - ZERO_POINT * activation_sum);
    }
    timed_sink = accumulators[0];
}

static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

/* DUPLICATE_OF: calc/bench_layer_kernel_ladder/src/main.c:fnv1a_32_update */
static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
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
    if (!find_archived_appvar_payload("ZPX", &activation_bytes) ||
        !find_archived_appvar_payload("ZPGO", &expected_accumulator_bytes)) {
        eclipse_fatal_error("ZPX or ZPGO appvar not found", 0);
        return 1;
    }
    for (unsigned int appvar_index = 0; appvar_index < WEIGHT_APPVAR_COUNT; appvar_index++) {
        if (!find_archived_appvar_payload(weight_appvar_names[appvar_index], &weight_appvar_bytes[appvar_index])) {
            eclipse_fatal_error("ZPW appvar not found", appvar_index);
            return 1;
        }
    }
    for (unsigned int input_index = 0; input_index < INPUT_FEATURES; input_index++) {
        activation_uint8[input_index] = activation_bytes[input_index];
    }

    /* Correctness run (first run of the layer), then the timing protocol. */
    run_whole_zero_point_mlt_layer();
    unsigned int accumulator_mismatch_count = 0;
    uint32_t accumulators_hash = 0x811C9DC5u;
    for (unsigned int output_index = 0; output_index < OUTPUT_FEATURES; output_index++) {
        int32_t expected_accumulator = read_int32_little_endian(expected_accumulator_bytes + 4 * output_index);
        if ((int32_t)accumulators[output_index] != expected_accumulator) {
            accumulator_mismatch_count++;
        }
        accumulators_hash = fnv1a_32_update_with_int32_little_endian(accumulators_hash, accumulators[output_index]);
    }

    run_whole_zero_point_mlt_layer();
    for (unsigned int repetition_index = 0; repetition_index < TIMING_REPETITIONS; repetition_index++) {
        start_32k_tick_timer_on_timer_2();
        run_whole_zero_point_mlt_layer();
        measured_layer_ticks_32k[repetition_index] = read_32k_tick_timer_on_timer_2();
    }
    sort_ascending_in_place(measured_layer_ticks_32k, TIMING_REPETITIONS);

    eclipse_result_block_record("timing_reps", TIMING_REPETITIONS);
    eclipse_result_block_record("tick_32k_min", measured_layer_ticks_32k[0]);
    eclipse_result_block_record("tick_32k_med", measured_layer_ticks_32k[TIMING_REPETITIONS / 2]);
    eclipse_result_block_record("tick_32k_max", measured_layer_ticks_32k[TIMING_REPETITIONS - 1]);
    eclipse_result_block_record("zpm_mism", accumulator_mismatch_count);
    eclipse_result_block_record("zpm_fnv", accumulators_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
