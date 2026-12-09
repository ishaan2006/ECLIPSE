/* calc/eclipse_compiled_dense_int8/src/main.c
   P4-T01: generic runner for a model compiled by compiler/eclipse_compile.py (program COMPMLP).

   The model is described by the generated header eclipse_model_layers.h (layer table, requantization constants,
   archive names). This file contains the two dense INT8 kernels and runs the layer table in order.
   Arithmetic is the same as calc/infer_mnist_int8_mlp/src/main.c (plain rung), so the results must match MLPINF
   bit for bit.

   Test vectors (written by make_mlp_appvars.py in build/P2-T04, not by the compiler yet):
     MLPI1..MLPI4 (1000 images, 250 each), MLPLBL (labels), MLPGOU (expected int32 logits).
   Results go to the ECLIPSE result block: mismatch counts, first mismatching image, correct count, logits hash. */
#include <stdbool.h>
#include <stdint.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "eclipse_model_layers.h"

_Static_assert(sizeof(int) == 3, "the 24-bit accumulator bound needs a 3-byte int (eZ80 ADL mode)");
_Static_assert(sizeof(long) == 4, "requantization needs a 32-bit long (eZ80)");

#define NUMBER_OF_TEST_IMAGES 1000
#define IMAGES_PER_TEST_APPVAR 250
#define NUMBER_OF_TEST_APPVARS 4
#define NUMBER_OF_GOLDEN_IMAGES 100

static const volatile uint8_t *weights_blob_bytes;
static const volatile uint8_t *test_image_appvar_bytes[NUMBER_OF_TEST_APPVARS];
static const volatile uint8_t *labels_bytes;
static const volatile int32_t *expected_logits_int32;

static uint8_t activation_buffers[2][ECLIPSE_MAXIMUM_ACTIVATION_FEATURES];
static long logits_int32[ECLIPSE_NUMBER_OF_OUTPUT_CLASSES];
static const uint8_t *timed_image_pixels;

static uint8_t clamp_scaled_to_uint8_after_relu(long scaled_value) {
    if (scaled_value < 0) {
        return 0;
    }
    if (scaled_value > 255) {
        return 255;
    }
    return (uint8_t)scaled_value;
}

/* DUPLICATE_OF: calc/infer_mnist_int8_mlp/src/main.c:run_dense_layer_int8_with_requantization (plain rung).
   The fixed MLPINF program keeps its own copy as the E006 reference rung. */
static void run_dense_int8_requant_relu_layer(const uint8_t *input_activations, unsigned int input_features,
                                              const int8_t *weight_rows, unsigned int output_features,
                                              uint8_t requant_multiplier, uint8_t requant_shift_bits,
                                              uint8_t *output_activations) {
    long rounding_offset = 1L << (requant_shift_bits - 1);
    for (unsigned int output_index = 0; output_index < output_features; output_index++) {
        const int8_t *weight_row = weight_rows + (unsigned long)output_index * input_features;
        int accumulator = 0;
        for (unsigned int input_index = 0; input_index < input_features; input_index++) {
            accumulator += (int)weight_row[input_index] * (int)input_activations[input_index];
        }
        long scaled = ((long)accumulator * (long)requant_multiplier + rounding_offset) >> requant_shift_bits;
        output_activations[output_index] = clamp_scaled_to_uint8_after_relu(scaled);
    }
}

static void run_dense_int8_accumulators_layer(const uint8_t *input_activations, unsigned int input_features,
                                              const int8_t *weight_rows, unsigned int output_features,
                                              long *output_accumulators) {
    for (unsigned int output_index = 0; output_index < output_features; output_index++) {
        const int8_t *weight_row = weight_rows + (unsigned long)output_index * input_features;
        int accumulator = 0;
        for (unsigned int input_index = 0; input_index < input_features; input_index++) {
            accumulator += (int)weight_row[input_index] * (int)input_activations[input_index];
        }
        output_accumulators[output_index] = accumulator;
    }
}

static void run_compiled_model_on_one_image(const uint8_t *pixels_input) {
    const uint8_t *layer_input = pixels_input;
    for (unsigned int layer_index = 0; layer_index < ECLIPSE_NUMBER_OF_LAYERS; layer_index++) {
        const eclipse_layer_descriptor_t *layer = &ECLIPSE_LAYERS[layer_index];
        const int8_t *weight_rows = (const int8_t *)(weights_blob_bytes + layer->weight_offset_bytes);
        if (layer->kernel_id == ECLIPSE_KERNEL_DENSE_INT8_REQUANT_RELU) {
            uint8_t *layer_output = activation_buffers[layer_index & 1u];
            run_dense_int8_requant_relu_layer(layer_input, layer->input_features, weight_rows, layer->output_features,
                                              (uint8_t)layer->requant_multiplier_uint8,
                                              (uint8_t)layer->requant_shift_bits, layer_output);
            layer_input = layer_output;
        } else {
            run_dense_int8_accumulators_layer(layer_input, layer->input_features, weight_rows, layer->output_features,
                                              logits_int32);
        }
    }
}

static void timed_compiled_inference_kernel(void) {
    run_compiled_model_on_one_image(timed_image_pixels);
}

static const uint8_t *test_image_pixels(unsigned int image_index) {
    unsigned int appvar_index = image_index / IMAGES_PER_TEST_APPVAR;
    unsigned int image_within_appvar = image_index % IMAGES_PER_TEST_APPVAR;
    return (const uint8_t *)test_image_appvar_bytes[appvar_index] +
           (unsigned long)image_within_appvar * ECLIPSE_INPUT_FEATURES;
}

static unsigned int first_maximum_logit_index(void) {
    unsigned int best_index = 0;
    for (unsigned int class_index = 1; class_index < ECLIPSE_NUMBER_OF_OUTPUT_CLASSES; class_index++) {
        if (logits_int32[class_index] > logits_int32[best_index]) {
            best_index = class_index;
        }
    }
    return best_index;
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
    static const char *const test_image_appvar_names[NUMBER_OF_TEST_APPVARS] = {"MLPI1", "MLPI2", "MLPI3", "MLPI4"};
    if (!find_archived_appvar_payload(ECLIPSE_WEIGHTS_APPVAR_NAME, &weights_blob_bytes)) {
        eclipse_fatal_error("weights appvar not found", 0);
        return 1;
    }
    /* Fail fast if the archive payload convention differs from the one measured on the stand-in ROM. */
    static const uint8_t first_weight_bytes_expected[4] = ECLIPSE_WEIGHTS_FIRST_BYTES_EXPECTED;
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        if (weights_blob_bytes[byte_index] != first_weight_bytes_expected[byte_index]) {
            eclipse_fatal_error("archive payload offset mismatch", byte_index);
            return 1;
        }
    }
    for (unsigned int appvar_index = 0; appvar_index < NUMBER_OF_TEST_APPVARS; appvar_index++) {
        if (!find_archived_appvar_payload(test_image_appvar_names[appvar_index], &test_image_appvar_bytes[appvar_index])) {
            eclipse_fatal_error("test image appvar not found", appvar_index);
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

    timed_image_pixels = test_image_pixels(0);
    eclipse_benchmark_statistics_t inference_statistics;
    eclipse_benchmark_measure_kernel_cycles(timed_compiled_inference_kernel, true, &inference_statistics);
    eclipse_benchmark_record_statistics_in_result_block("cmp_inf1", &inference_statistics);

    uint32_t logits_hash = 2166136261u;
    uint32_t mismatch_count_golden_100 = 0;
    uint32_t mismatch_count_1000 = 0;
    uint32_t first_mismatching_image_index = NUMBER_OF_TEST_IMAGES;
    uint32_t correct_classification_count_1000 = 0;

    for (unsigned int image_index = 0; image_index < NUMBER_OF_TEST_IMAGES; image_index++) {
        run_compiled_model_on_one_image(test_image_pixels(image_index));
        logits_hash = fnv1a_32_update(logits_hash, (const uint8_t *)logits_int32, sizeof(logits_int32));
        for (unsigned int class_index = 0; class_index < ECLIPSE_NUMBER_OF_OUTPUT_CLASSES; class_index++) {
            long expected = expected_logits_int32[image_index * ECLIPSE_NUMBER_OF_OUTPUT_CLASSES + class_index];
            if (logits_int32[class_index] != expected) {
                mismatch_count_1000++;
                if (image_index < NUMBER_OF_GOLDEN_IMAGES) {
                    mismatch_count_golden_100++;
                }
                if (first_mismatching_image_index == NUMBER_OF_TEST_IMAGES) {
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
