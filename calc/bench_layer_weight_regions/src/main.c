/* calc/bench_layer_weight_regions/src/main.c
   E004 weights in RAM, VRAM or an archived AppVar (P3-T01). Program BENCHLAY.

   One dense int8 layer: 256 inputs, 64 outputs, 16384 int8 weights, uint8 input activations kept in RAM for all
   three placements. The weights are copied into each region before timing (setup, not timed). The timed kernel is
   the same plain C loop for every placement; only the weight pointer changes.

   Each placement records the median/min/max/overhead of 31 samples (shared protocol) and a checksum of the 64
   24-bit accumulators, so the host can check bit-exactness against reference/dense_layer_int8_checksum.py.

   Overflow bound: 256 * 127 * 255 = 8290560 < 2^23, so every accumulator fits the signed 24-bit int (checked below). */
#include <stdbool.h>
#include <stdint.h>
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"

_Static_assert(sizeof(int) == 3, "the 24-bit accumulator bound needs a 3-byte int (eZ80 ADL mode)");
_Static_assert(256 * 127 * 255 < 8388608, "accumulator bound: 256 * 127 * 255 must stay below 2^23");

#define LAYER_INPUT_FEATURES 256u
#define LAYER_OUTPUT_FEATURES 64u
#define LAYER_WEIGHT_BYTES (LAYER_INPUT_FEATURES * LAYER_OUTPUT_FEATURES)
#define VRAM_BASE_ADDRESS 0xD40000u
#define ARCHIVE_APPVAR_NAME "ECLAY"
#define CHECKED_BYTES_AT_EACH_END 4u

static uint8_t ram_weight_bytes[LAYER_WEIGHT_BYTES];
static uint8_t input_activations_uint8[LAYER_INPUT_FEATURES];
static int output_accumulators[LAYER_OUTPUT_FEATURES];

/* Set by measure_layer_with_weights_in_region before each measurement. */
static const volatile int8_t *selected_weight_bytes;

/* Deterministic patterns; the Python generator and the host reference use the same formulas. */
static uint8_t weight_pattern_byte(unsigned int weight_index) {
    return (uint8_t)((weight_index * 13u + (weight_index >> 8) * 5u + 3u) & 0xFFu);
}

static uint8_t input_pattern_byte(unsigned int input_index) {
    return (uint8_t)((input_index * 11u + 7u) & 0xFFu);
}

static void kernel_dense_layer_int8_256_by_64(void) {
    const volatile int8_t *weights = selected_weight_bytes;
    for (unsigned int output_index = 0; output_index < LAYER_OUTPUT_FEATURES; output_index++) {
        int accumulator = 0;
        const unsigned int row_start_index = output_index * LAYER_INPUT_FEATURES;
        for (unsigned int input_index = 0; input_index < LAYER_INPUT_FEATURES; input_index++) {
            accumulator += (int)weights[row_start_index + input_index] * (int)input_activations_uint8[input_index];
        }
        output_accumulators[output_index] = accumulator;
    }
}

/* FNV-style polynomial over the 24-bit accumulators: h = h * 31 + (accumulator & 0xFFFFFF). */
static uint32_t checksum_of_output_accumulators(void) {
    uint32_t checksum = 0;
    for (unsigned int output_index = 0; output_index < LAYER_OUTPUT_FEATURES; output_index++) {
        unsigned int accumulator_24_bit = (unsigned int)output_accumulators[output_index] & 0xFFFFFFu;
        checksum = checksum * 31u + accumulator_24_bit;
    }
    return checksum;
}

static void measure_layer_with_weights_in_region(const char *measurement_prefix_ascii,
                                                 const char *checksum_name_ascii,
                                                 const volatile int8_t *weight_bytes) {
    if (weight_bytes == NULL) {
        eclipse_fatal_error("weight region pointer is NULL", 0);
        return;
    }
    selected_weight_bytes = weight_bytes;
    eclipse_benchmark_statistics_t statistics;
    eclipse_benchmark_measure_kernel_cycles(kernel_dense_layer_int8_256_by_64, false, &statistics);
    eclipse_benchmark_record_statistics_in_result_block(measurement_prefix_ascii, &statistics);
    eclipse_result_block_record(checksum_name_ascii, checksum_of_output_accumulators());
}

static void fill_ram_weights_and_activations(void) {
    for (unsigned int input_index = 0; input_index < LAYER_INPUT_FEATURES; input_index++) {
        input_activations_uint8[input_index] = input_pattern_byte(input_index);
    }
}

int main(void) {
    const volatile uint8_t *archive_payload_bytes = NULL;
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload(ARCHIVE_APPVAR_NAME, &archive_payload_bytes)) {
        eclipse_fatal_error("ECLAY appvar not found", 0);
        return 1;
    }
    /* Fail fast if the archive payload convention differs from the one measured on the stand-in ROM. */
    for (unsigned int byte_index = 0; byte_index < CHECKED_BYTES_AT_EACH_END; byte_index++) {
        if (archive_payload_bytes[byte_index] != weight_pattern_byte(byte_index)) {
            eclipse_fatal_error("archive payload offset mismatch", byte_index);
            return 1;
        }
    }

    fill_ram_weights_and_activations();
    volatile uint8_t *vram_weight_bytes = (volatile uint8_t *)VRAM_BASE_ADDRESS;
    for (unsigned int weight_index = 0; weight_index < LAYER_WEIGHT_BYTES; weight_index++) {
        ram_weight_bytes[weight_index] = archive_payload_bytes[weight_index];
        vram_weight_bytes[weight_index] = archive_payload_bytes[weight_index];
    }

    measure_layer_with_weights_in_region("ram_layer", "ram_out_chk", (const volatile int8_t *)ram_weight_bytes);
    measure_layer_with_weights_in_region("vram_layer", "vram_out_chk", (const volatile int8_t *)vram_weight_bytes);
    measure_layer_with_weights_in_region("arch_layer", "arch_out_chk", (const volatile int8_t *)archive_payload_bytes);

    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
