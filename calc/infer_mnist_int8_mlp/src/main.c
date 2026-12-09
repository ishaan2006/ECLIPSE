/* calc/infer_mnist_int8_mlp/src/main.c
   P2-T04: INT8 MNIST MLP 256-64-64-10 on the calculator (program MLPINF, emulator first).

   Plain C that mirrors reference/int8_mlp_reference.py operation by operation (manual section 4.4, SIMPLE FIRST):
     accumulator = sum of int8 weight * uint8 activation (24-bit `int` on eZ80, bound checked by the reference)
     scaled      = (accumulator * multiplier + 2^(shift-1)) >> shift          (32-bit `long`, arithmetic shift)
     hidden      = clamp(scaled, 0, 255) after ReLU
   The last layer returns raw accumulators (logits). The class is the first index of the maximum logit.

   Data is read in place from archived AppVars (no RAM copy):
     MLPW (weights), MLPI1..MLPI4 (1000 test images, 250 per AppVar), MLPLBL (labels), MLPGOU (expected logits).
   Results go to the ECLIPSE result block: logit mismatches on the 100 golden images and on all 1000 images,
   the first mismatching image, correct-classification count, the FNV-1a 32 hash of all logits, and the median
   cycles of one inference (protocol in eclipse_benchmark_protocol.h). */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

_Static_assert(sizeof(int) == 3, "the 24-bit accumulator bound needs a 3-byte int (eZ80 ADL mode)");
_Static_assert(sizeof(long) == 4, "requantization needs a 32-bit long (eZ80)");

#define INPUT_FEATURES 256
#define HIDDEN_FEATURES_1 64
#define HIDDEN_FEATURES_2 64
#define NUMBER_OF_CLASSES 10
#define NUMBER_OF_IMAGES 1000
#define IMAGES_PER_APPVAR 250
#define NUMBER_OF_IMAGE_APPVARS 4
#define NUMBER_OF_GOLDEN_IMAGES 100

/* Weight blob offsets inside MLPW (from the IR, models/mnist_int8_mlp/mnist_int8_mlp.eclipse.json). */
#define WEIGHTS_LAYER_1_OFFSET_BYTES 0
#define WEIGHTS_LAYER_2_OFFSET_BYTES 16384
#define WEIGHTS_LAYER_3_OFFSET_BYTES 20480

/* Requantization from the IR "requantization" objects. Checked against the IR by tests/test_mlp_inference_in_cemu.py. */
#define REQUANT_LAYER_1_MULTIPLIER 157
#define REQUANT_LAYER_1_SHIFT_BITS 16
#define REQUANT_LAYER_2_MULTIPLIER 182
#define REQUANT_LAYER_2_SHIFT_BITS 15
#ifdef MLP_ZERO_POINT_WEIGHTS
#define WEIGHTS_APPVAR_NAME "MLPZ"
#define WEIGHTS_FIRST_BYTES_EXPECTED {0x7C, 0x72, 0x5D, 0x49}  /* IR first weight bytes plus 128 */
#else
#define WEIGHTS_APPVAR_NAME "MLPW"
#define WEIGHTS_FIRST_BYTES_EXPECTED {0xFC, 0xF2, 0xDD, 0xC9}  /* IR first weight bytes, int8 */
#endif

static const volatile uint8_t *weights_blob_bytes;
static const volatile uint8_t *image_appvar_bytes[NUMBER_OF_IMAGE_APPVARS];
static const volatile uint8_t *labels_bytes;
static const volatile int32_t *expected_logits_int32;

static uint8_t hidden_activations_layer_1[HIDDEN_FEATURES_1];
static uint8_t hidden_activations_layer_2[HIDDEN_FEATURES_2];
static long logits_int32[NUMBER_OF_CLASSES];

/* Timed kernel input: one image pointer, set before the measurement. */
static const uint8_t *timed_image_pixels;
static volatile long timed_sink;

/* Rung 2 of the E006 ladder (MLP_ZERO_POINT_WEIGHTS): the archived weights are stored as uint8 = int8 + 128 (AppVar
   MLPZ). sum(w * x) = sum(u * x) - 128 * sum(x), exact in integers. sum(x) is computed once per input vector.
   The unsigned 24-bit sum may wrap; the true accumulator is inside the signed 24-bit range (bound checked by the
   reference), so the modular result cast to int is the exact accumulator. Plain mode is the reference rung. */
static unsigned int sum_of_uint8_activations(const uint8_t *input_activations, unsigned int number_of_input_features) {
    unsigned int activation_sum = 0;
    for (unsigned int input_index = 0; input_index < number_of_input_features; input_index++) {
        activation_sum += input_activations[input_index];
    }
    return activation_sum;
}

#ifdef MLP_MLT_KERNEL
/* Rung 3 (asm/dot_row_mlt.s): the routine reads these globals and returns the unsigned sum in HL. */
const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);
#endif

static int dot_product_weight_row_with_activations(const int8_t *weight_row, const uint8_t *input_activations,
                                                   unsigned int number_of_input_features,
                                                   unsigned int input_activation_sum) {
#if defined(MLP_MLT_KERNEL)
    mlt_row_pointer = (const uint8_t *)weight_row;
    mlt_activation_pointer = input_activations;
    mlt_element_count = number_of_input_features;
    unsigned int unsigned_product_sum_mlt = dot_row_mlt_sum();
    return (int)(unsigned int)(unsigned_product_sum_mlt - 128u * input_activation_sum);
#elif defined(MLP_ZERO_POINT_WEIGHTS)
    const uint8_t *unsigned_weight_row = (const uint8_t *)weight_row;
    unsigned int unsigned_product_sum = 0;
    for (unsigned int input_index = 0; input_index < number_of_input_features; input_index++) {
        unsigned_product_sum += (unsigned int)unsigned_weight_row[input_index] * (unsigned int)input_activations[input_index];
    }
    return (int)(unsigned int)(unsigned_product_sum - 128u * input_activation_sum);
#else
    (void)input_activation_sum;
    int accumulator = 0;
    for (unsigned int input_index = 0; input_index < number_of_input_features; input_index++) {
        accumulator += (int)weight_row[input_index] * (int)input_activations[input_index];
    }
    return accumulator;
#endif
}

static uint8_t clamp_scaled_to_uint8_after_relu(long scaled_value) {
    if (scaled_value < 0) {
        return 0;
    }
    if (scaled_value > 255) {
        return 255;
    }
    return (uint8_t)scaled_value;
}

static void run_dense_layer_int8_with_requantization(const uint8_t *input_activations, unsigned int number_of_input_features,
                                                     const int8_t *weight_rows, unsigned int number_of_output_features,
                                                     uint8_t requant_multiplier, uint8_t requant_shift_bits,
                                                     uint8_t *output_activations) {
#ifdef MLP_ZERO_POINT_WEIGHTS
    const unsigned int input_activation_sum = sum_of_uint8_activations(input_activations, number_of_input_features);
#else
    const unsigned int input_activation_sum = 0;
#endif
    for (unsigned int output_index = 0; output_index < number_of_output_features; output_index++) {
        const int8_t *weight_row = weight_rows + (unsigned long)output_index * number_of_input_features;
        int accumulator = dot_product_weight_row_with_activations(weight_row, input_activations, number_of_input_features,
                                                                  input_activation_sum);
        long rounding_offset = 1L << (requant_shift_bits - 1);
        long scaled = ((long)accumulator * (long)requant_multiplier + rounding_offset) >> requant_shift_bits;
        output_activations[output_index] = clamp_scaled_to_uint8_after_relu(scaled);
    }
}

static void run_final_dense_layer_int8_accumulators(const uint8_t *input_activations, const int8_t *weight_rows) {
#ifdef MLP_ZERO_POINT_WEIGHTS
    const unsigned int input_activation_sum = sum_of_uint8_activations(input_activations, HIDDEN_FEATURES_2);
#else
    const unsigned int input_activation_sum = 0;
#endif
    for (unsigned int output_index = 0; output_index < NUMBER_OF_CLASSES; output_index++) {
        const int8_t *weight_row = weight_rows + (unsigned long)output_index * HIDDEN_FEATURES_2;
        logits_int32[output_index] = dot_product_weight_row_with_activations(weight_row, input_activations, HIDDEN_FEATURES_2,
                                                                             input_activation_sum);
    }
}

static void run_mlp_inference_on_one_image(const uint8_t *pixels_256) {
    const int8_t *weights_layer_1 = (const int8_t *)(weights_blob_bytes + WEIGHTS_LAYER_1_OFFSET_BYTES);
    const int8_t *weights_layer_2 = (const int8_t *)(weights_blob_bytes + WEIGHTS_LAYER_2_OFFSET_BYTES);
    const int8_t *weights_layer_3 = (const int8_t *)(weights_blob_bytes + WEIGHTS_LAYER_3_OFFSET_BYTES);
    run_dense_layer_int8_with_requantization(pixels_256, INPUT_FEATURES, weights_layer_1, HIDDEN_FEATURES_1,
                                             REQUANT_LAYER_1_MULTIPLIER, REQUANT_LAYER_1_SHIFT_BITS,
                                             hidden_activations_layer_1);
    run_dense_layer_int8_with_requantization(hidden_activations_layer_1, HIDDEN_FEATURES_1, weights_layer_2,
                                             HIDDEN_FEATURES_2, REQUANT_LAYER_2_MULTIPLIER, REQUANT_LAYER_2_SHIFT_BITS,
                                             hidden_activations_layer_2);
    run_final_dense_layer_int8_accumulators(hidden_activations_layer_2, weights_layer_3);
}

static const uint8_t *image_pixels_by_index(unsigned int image_index) {
    unsigned int appvar_index = image_index / IMAGES_PER_APPVAR;
    unsigned int image_within_appvar = image_index % IMAGES_PER_APPVAR;
    return (const uint8_t *)image_appvar_bytes[appvar_index] + (unsigned long)image_within_appvar * INPUT_FEATURES;
}

static unsigned int first_maximum_logit_index(void) {
    unsigned int best_index = 0;
    for (unsigned int class_index = 1; class_index < NUMBER_OF_CLASSES; class_index++) {
        if (logits_int32[class_index] > logits_int32[best_index]) {
            best_index = class_index;
        }
    }
    return best_index;
}

static void timed_inference_kernel(void) {
    run_mlp_inference_on_one_image(timed_image_pixels);
    timed_sink = logits_int32[0];
}

static uint32_t fnv1a_32_update(uint32_t hash_value, const uint8_t *bytes, unsigned int byte_count) {
    for (unsigned int byte_index = 0; byte_index < byte_count; byte_index++) {
        hash_value ^= bytes[byte_index];
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

int main(void) {
    eclipse_result_block_begin();
    static const char *const image_appvar_names[NUMBER_OF_IMAGE_APPVARS] = {"MLPI1", "MLPI2", "MLPI3", "MLPI4"};
    if (!find_archived_appvar_payload(WEIGHTS_APPVAR_NAME, &weights_blob_bytes)) {
        eclipse_fatal_error("weights appvar not found", 0);
        return 1;
    }
    /* Fail fast if the archive payload convention is not the one measured on the stand-in ROM. */
    static const uint8_t first_weight_bytes_expected[4] = WEIGHTS_FIRST_BYTES_EXPECTED;
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        if (weights_blob_bytes[byte_index] != first_weight_bytes_expected[byte_index]) {
            eclipse_fatal_error("archive payload offset mismatch", byte_index);
            return 1;
        }
    }
    for (unsigned int appvar_index = 0; appvar_index < NUMBER_OF_IMAGE_APPVARS; appvar_index++) {
        if (!find_archived_appvar_payload(image_appvar_names[appvar_index], &image_appvar_bytes[appvar_index])) {
            eclipse_fatal_error("image appvar not found", appvar_index);
            return 1;
        }
    }
    if (!find_archived_appvar_payload("MLPLBL", &labels_bytes)) {
        eclipse_fatal_error("MLPLBL appvar not found", 0);
        return 1;
    }
    const volatile uint8_t *expected_logits_bytes = NULL;
    if (!find_archived_appvar_payload("MLPGOU", &expected_logits_bytes)) {
        eclipse_fatal_error("MLPGOU appvar not found", 0);
        return 1;
    }
    expected_logits_int32 = (const volatile int32_t *)expected_logits_bytes;

    timed_image_pixels = image_pixels_by_index(0);
    eclipse_benchmark_statistics_t inference_statistics;
    eclipse_benchmark_measure_kernel_cycles(timed_inference_kernel, true, &inference_statistics);
    eclipse_benchmark_record_statistics_in_result_block("mlp_inf1", &inference_statistics);

    uint32_t logits_hash = 2166136261u;
    uint32_t mismatch_count_golden_100 = 0;
    uint32_t mismatch_count_1000 = 0;
    uint32_t first_mismatching_image_index = NUMBER_OF_IMAGES;
    uint32_t correct_classification_count_1000 = 0;

    for (unsigned int image_index = 0; image_index < NUMBER_OF_IMAGES; image_index++) {
        run_mlp_inference_on_one_image(image_pixels_by_index(image_index));
        logits_hash = fnv1a_32_update(logits_hash, (const uint8_t *)logits_int32, sizeof(logits_int32));
        for (unsigned int class_index = 0; class_index < NUMBER_OF_CLASSES; class_index++) {
            long expected = expected_logits_int32[image_index * NUMBER_OF_CLASSES + class_index];
            if (logits_int32[class_index] != expected) {
                mismatch_count_1000++;
                if (image_index < NUMBER_OF_GOLDEN_IMAGES) {
                    mismatch_count_golden_100++;
                }
                if (first_mismatching_image_index == NUMBER_OF_IMAGES) {
                    first_mismatching_image_index = image_index;
                }
            }
        }
        if (first_maximum_logit_index() == labels_bytes[image_index]) {
            correct_classification_count_1000++;
        }
    }

    eclipse_result_block_record("golden100_mism", mismatch_count_golden_100);
    eclipse_result_block_record("all1000_mism", mismatch_count_1000);
    eclipse_result_block_record("first_mism_idx", first_mismatching_image_index);
    eclipse_result_block_record("correct_1000", correct_classification_count_1000);
    eclipse_result_block_record("logits_fnv1a32", logits_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
