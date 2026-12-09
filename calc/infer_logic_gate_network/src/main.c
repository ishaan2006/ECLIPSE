/* calc/infer_logic_gate_network/src/main.c
   P2-T06: MNIST logic gate network interpreter on the calculator (program LGNINF, byte variant).

   Mirrors reference/logic_gate_network_reference.py byte for byte:
     signals: 768 input bytes (pixel * 3 + threshold index; thresholds 64, 128, 192), then one byte per gate.
     Each byte is 0x00 (false) or 0xFF (true). Gate g reads signals[a] and signals[b] (uint16 LE indices from its
     5-byte record) and writes signals[768 + g] = function(a, b) with the 16 bitwise functions of the manual.
     Class score = count of 0xFF outputs in each of 10 equal groups of the last layer (800 outputs each).
     The predicted class is the first maximum.

   The gate table lives in four archived AppVars (LGNG01..LGNG04, one per layer, 8000 records each), read in place.
   Golden images (LGNGIN) and expected counts (LGNGOU) are checked: mismatch count, first mismatching case and an
   FNV-1a 32 hash of all counts go to the result block. The median cycles of one image is recorded too. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define INPUT_PIXELS_PER_IMAGE 256
#define THERMOMETER_BITS_PER_PIXEL 3
#define INPUT_SIGNAL_COUNT (INPUT_PIXELS_PER_IMAGE * THERMOMETER_BITS_PER_PIXEL)
#define NUMBER_OF_LAYERS 4
#define GATES_PER_LAYER 8000
#define TOTAL_GATES (NUMBER_OF_LAYERS * GATES_PER_LAYER)
#define TOTAL_SIGNAL_COUNT (INPUT_SIGNAL_COUNT + TOTAL_GATES)
#define GATE_RECORD_BYTES 5
#define NUMBER_OF_CLASSES 10
#define OUTPUT_GROUP_SIZE (GATES_PER_LAYER / NUMBER_OF_CLASSES)
#define NUMBER_OF_GOLDEN_IMAGES 100
#define TRUE_BYTE 0xFF
#define FALSE_BYTE 0x00

_Static_assert(TOTAL_SIGNAL_COUNT <= 65535, "signal indices are uint16 in the gate records");
_Static_assert(GATES_PER_LAYER % NUMBER_OF_CLASSES == 0, "output gates must split into equal class groups");

/* First gate record of the frozen table (models/mnist_logic_gate_network/mnist_logic_gate_network.gates.bin).
   Checked at start-up: a different archive pointer convention on another OS fails loudly. */
static const uint8_t first_gate_record_from_frozen_table[GATE_RECORD_BYTES] = {13, 141, 2, 62, 1};

static uint8_t signal_bytes[TOTAL_SIGNAL_COUNT];
static const volatile uint8_t *gate_table_bytes_per_layer[NUMBER_OF_LAYERS];
static const volatile uint8_t *golden_image_bytes;
static const volatile uint8_t *golden_count_bytes_uint16_le;
static uint16_t class_true_counts[NUMBER_OF_CLASSES];
static volatile uint16_t timed_sink;

/* DUPLICATE_OF: calc/infer_mnist_int8_mlp/src/main.c:find_archived_appvar_payload */
static uint8_t apply_gate_function_bytes(uint8_t function_index, uint8_t input_a, uint8_t input_b) {
    switch (function_index) {
        case 0: return FALSE_BYTE;
        case 1: return input_a & input_b;
        case 2: return input_a & (uint8_t)~input_b;
        case 3: return input_a;
        case 4: return (uint8_t)~input_a & input_b;
        case 5: return input_b;
        case 6: return input_a ^ input_b;
        case 7: return input_a | input_b;
        case 8: return (uint8_t)~(input_a | input_b);
        case 9: return (uint8_t)~(input_a ^ input_b);
        case 10: return (uint8_t)~input_b;
        case 11: return input_a | (uint8_t)~input_b;
        case 12: return (uint8_t)~input_a;
        case 13: return (uint8_t)~input_a | input_b;
        case 14: return (uint8_t)~(input_a & input_b);
        default: return TRUE_BYTE;
    }
}

#ifndef LGN_BITSLICED
static void binarize_pixels_into_thermometer_signal_bytes(const uint8_t *pixels_256) {
    for (unsigned int pixel_index = 0; pixel_index < INPUT_PIXELS_PER_IMAGE; pixel_index++) {
        uint8_t pixel_value = pixels_256[pixel_index];
        signal_bytes[pixel_index * 3u + 0u] = (pixel_value >= 64) ? TRUE_BYTE : FALSE_BYTE;
        signal_bytes[pixel_index * 3u + 1u] = (pixel_value >= 128) ? TRUE_BYTE : FALSE_BYTE;
        signal_bytes[pixel_index * 3u + 2u] = (pixel_value >= 192) ? TRUE_BYTE : FALSE_BYTE;
    }
}

#endif

static void evaluate_all_gates_in_order(void) {
    unsigned int gate_index = 0;
    for (unsigned int layer_index = 0; layer_index < NUMBER_OF_LAYERS; layer_index++) {
        const volatile uint8_t *record = gate_table_bytes_per_layer[layer_index];
        for (unsigned int gate_within_layer = 0; gate_within_layer < GATES_PER_LAYER; gate_within_layer++) {
            uint8_t function_index = record[0];
            unsigned int input_a_index = (unsigned int)record[1] | ((unsigned int)record[2] << 8);
            unsigned int input_b_index = (unsigned int)record[3] | ((unsigned int)record[4] << 8);
            unsigned int signal_index_of_this_gate = INPUT_SIGNAL_COUNT + gate_index;
            if (function_index > 15u) {
                eclipse_fatal_error("gate function index above 15", function_index);
            }
            if (input_a_index >= signal_index_of_this_gate || input_b_index >= signal_index_of_this_gate) {
                eclipse_fatal_error("gate reads a signal that does not exist yet", gate_index);
            }
            signal_bytes[signal_index_of_this_gate] =
                apply_gate_function_bytes(function_index, signal_bytes[input_a_index], signal_bytes[input_b_index]);
            record += GATE_RECORD_BYTES;
            gate_index++;
        }
    }
}

#ifdef LGN_BITSLICED
/* Bit-sliced variant: bit i of every signal byte belongs to image (first_image_of_group + i). Images past the golden
   set are zero and their results are ignored. The gate functions are bitwise, so evaluation is unchanged. */
#define IMAGES_PER_BYTE 8
static void binarize_group_of_eight_images_into_bit_sliced_signal_bytes(unsigned int first_image_of_group) {
    for (unsigned int pixel_index = 0; pixel_index < INPUT_PIXELS_PER_IMAGE; pixel_index++) {
        uint8_t slice_bits_for_threshold[THERMOMETER_BITS_PER_PIXEL] = {0, 0, 0};
        for (unsigned int bit_in_byte = 0; bit_in_byte < IMAGES_PER_BYTE; bit_in_byte++) {
            unsigned int image_index = first_image_of_group + bit_in_byte;
            if (image_index < NUMBER_OF_GOLDEN_IMAGES) {
                uint8_t pixel_value = golden_image_bytes[image_index * INPUT_PIXELS_PER_IMAGE + pixel_index];
                if (pixel_value >= 64) slice_bits_for_threshold[0] |= (uint8_t)(1u << bit_in_byte);
                if (pixel_value >= 128) slice_bits_for_threshold[1] |= (uint8_t)(1u << bit_in_byte);
                if (pixel_value >= 192) slice_bits_for_threshold[2] |= (uint8_t)(1u << bit_in_byte);
            }
        }
        for (unsigned int threshold_index = 0; threshold_index < THERMOMETER_BITS_PER_PIXEL; threshold_index++) {
            signal_bytes[pixel_index * THERMOMETER_BITS_PER_PIXEL + threshold_index] = slice_bits_for_threshold[threshold_index];
        }
    }
}

/* Per-image class counts from bit i of the output bytes. */
static void count_true_outputs_per_class_for_each_image_bit(uint16_t counts_per_bit[IMAGES_PER_BYTE][NUMBER_OF_CLASSES]) {
    const unsigned int first_output_signal = INPUT_SIGNAL_COUNT + TOTAL_GATES - GATES_PER_LAYER;
    for (unsigned int class_index = 0; class_index < NUMBER_OF_CLASSES; class_index++) {
        for (unsigned int bit_in_byte = 0; bit_in_byte < IMAGES_PER_BYTE; bit_in_byte++) {
            counts_per_bit[bit_in_byte][class_index] = 0;
        }
        for (unsigned int output_within_class = 0; output_within_class < OUTPUT_GROUP_SIZE; output_within_class++) {
            uint8_t output_byte = signal_bytes[first_output_signal + class_index * OUTPUT_GROUP_SIZE + output_within_class];
            for (unsigned int bit_in_byte = 0; bit_in_byte < IMAGES_PER_BYTE; bit_in_byte++) {
                counts_per_bit[bit_in_byte][class_index] += (uint16_t)((output_byte >> bit_in_byte) & 1u);
            }
        }
    }
}
#endif

#ifndef LGN_BITSLICED
static void count_true_outputs_per_class(void) {
    const unsigned int first_output_signal = INPUT_SIGNAL_COUNT + TOTAL_GATES - GATES_PER_LAYER;
    for (unsigned int class_index = 0; class_index < NUMBER_OF_CLASSES; class_index++) {
        uint16_t true_count = 0;
        for (unsigned int output_within_class = 0; output_within_class < OUTPUT_GROUP_SIZE; output_within_class++) {
            unsigned int signal_index = first_output_signal + class_index * OUTPUT_GROUP_SIZE + output_within_class;
            if (signal_bytes[signal_index] == TRUE_BYTE) {
                true_count++;
            }
        }
        class_true_counts[class_index] = true_count;
    }
}

#endif

static unsigned int first_maximum_class_index(void) {
    unsigned int best_index = 0;
    for (unsigned int class_index = 1; class_index < NUMBER_OF_CLASSES; class_index++) {
        if (class_true_counts[class_index] > class_true_counts[best_index]) {
            best_index = class_index;
        }
    }
    return best_index;
}

#ifndef LGN_BITSLICED
static void run_gate_network_on_one_golden_image(unsigned int image_index) {
    binarize_pixels_into_thermometer_signal_bytes((const uint8_t *)golden_image_bytes + image_index * INPUT_PIXELS_PER_IMAGE);
    evaluate_all_gates_in_order();
    count_true_outputs_per_class();
}
#endif

#ifdef LGN_BITSLICED
static void timed_group_kernel(void) {
    binarize_group_of_eight_images_into_bit_sliced_signal_bytes(0);
    evaluate_all_gates_in_order();
    timed_sink = signal_bytes[INPUT_SIGNAL_COUNT];
}
#else
static void timed_one_image_kernel(void) {
    run_gate_network_on_one_golden_image(0);
    timed_sink = class_true_counts[0];
}
#endif

static uint32_t fnv1a_32_update(uint32_t hash_value, const uint8_t *bytes, unsigned int byte_count) {
    for (unsigned int byte_index = 0; byte_index < byte_count; byte_index++) {
        hash_value ^= bytes[byte_index];
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

int main(void) {
    eclipse_result_block_begin();
    static const char *const gate_appvar_names[NUMBER_OF_LAYERS] = {"LGNG01", "LGNG02", "LGNG03", "LGNG04"};
    for (unsigned int layer_index = 0; layer_index < NUMBER_OF_LAYERS; layer_index++) {
        if (!find_archived_appvar_payload(gate_appvar_names[layer_index], &gate_table_bytes_per_layer[layer_index])) {
            eclipse_fatal_error("gate appvar not found", layer_index);
            return 1;
        }
    }
    for (unsigned int byte_index = 0; byte_index < GATE_RECORD_BYTES; byte_index++) {
        if (gate_table_bytes_per_layer[0][byte_index] != first_gate_record_from_frozen_table[byte_index]) {
            eclipse_fatal_error("archive payload offset mismatch", byte_index);
            return 1;
        }
    }
    if (!find_archived_appvar_payload("LGNGIN", &golden_image_bytes)) {
        eclipse_fatal_error("LGNGIN appvar not found", 0);
        return 1;
    }
    if (!find_archived_appvar_payload("LGNGOU", &golden_count_bytes_uint16_le)) {
        eclipse_fatal_error("LGNGOU appvar not found", 0);
        return 1;
    }

    eclipse_benchmark_statistics_t timed_statistics;
#ifdef LGN_BITSLICED
    eclipse_benchmark_measure_kernel_cycles(timed_group_kernel, true, &timed_statistics);
    eclipse_benchmark_record_statistics_in_result_block("lgn_grp8", &timed_statistics);
#else
    eclipse_benchmark_measure_kernel_cycles(timed_one_image_kernel, true, &timed_statistics);
    eclipse_benchmark_record_statistics_in_result_block("lgn_inf1", &timed_statistics);
#endif

    uint32_t counts_hash = 2166136261u;
    uint32_t mismatch_count_golden = 0;
    uint32_t first_mismatching_image_index = NUMBER_OF_GOLDEN_IMAGES;
#ifdef LGN_BITSLICED
    for (unsigned int first_image_of_group = 0; first_image_of_group < NUMBER_OF_GOLDEN_IMAGES; first_image_of_group += IMAGES_PER_BYTE) {
        binarize_group_of_eight_images_into_bit_sliced_signal_bytes(first_image_of_group);
        evaluate_all_gates_in_order();
        uint16_t counts_per_bit[IMAGES_PER_BYTE][NUMBER_OF_CLASSES];
        count_true_outputs_per_class_for_each_image_bit(counts_per_bit);
        for (unsigned int bit_in_byte = 0; bit_in_byte < IMAGES_PER_BYTE; bit_in_byte++) {
            unsigned int image_index = first_image_of_group + bit_in_byte;
            if (image_index >= NUMBER_OF_GOLDEN_IMAGES) {
                break;
            }
            counts_hash = fnv1a_32_update(counts_hash, (const uint8_t *)counts_per_bit[bit_in_byte], sizeof(counts_per_bit[0]));
            for (unsigned int class_index = 0; class_index < NUMBER_OF_CLASSES; class_index++) {
                class_true_counts[class_index] = counts_per_bit[bit_in_byte][class_index];
                const volatile uint8_t *expected_bytes = golden_count_bytes_uint16_le + (image_index * NUMBER_OF_CLASSES + class_index) * 2u;
                uint16_t expected_count = (uint16_t)(expected_bytes[0] | (expected_bytes[1] << 8));
                if (class_true_counts[class_index] != expected_count) {
                    mismatch_count_golden++;
                    if (first_mismatching_image_index == NUMBER_OF_GOLDEN_IMAGES) {
                        first_mismatching_image_index = image_index;
                    }
                }
            }
        }
    }
#else
    for (unsigned int image_index = 0; image_index < NUMBER_OF_GOLDEN_IMAGES; image_index++) {
        run_gate_network_on_one_golden_image(image_index);
        counts_hash = fnv1a_32_update(counts_hash, (const uint8_t *)class_true_counts, sizeof(class_true_counts));
        for (unsigned int class_index = 0; class_index < NUMBER_OF_CLASSES; class_index++) {
            const volatile uint8_t *expected_bytes = golden_count_bytes_uint16_le + (image_index * NUMBER_OF_CLASSES + class_index) * 2u;
            uint16_t expected_count = (uint16_t)(expected_bytes[0] | (expected_bytes[1] << 8));
            if (class_true_counts[class_index] != expected_count) {
                mismatch_count_golden++;
                if (first_mismatching_image_index == NUMBER_OF_GOLDEN_IMAGES) {
                    first_mismatching_image_index = image_index;
                }
            }
        }
    }
#endif
    eclipse_result_block_record("golden100_mism", mismatch_count_golden);
    eclipse_result_block_record("first_mism_img", first_mismatching_image_index);
    eclipse_result_block_record("counts_fnv1a32", counts_hash);
    eclipse_result_block_record("last_pred_class", first_maximum_class_index());
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
