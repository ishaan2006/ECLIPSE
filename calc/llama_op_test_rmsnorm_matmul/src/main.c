/* calc/llama_op_test_rmsnorm_matmul/src/main.c
   P3-T05.4.1: program LLOPT tests two stories260K operations on the calculator against the host integer reference.

   Operations (same order of operations as reference/integer_llama_reference.py):
     rmsnorm_q16            sum of squares in int64, integer square root, reciprocal, Q12 weight
     matmul_int8_q16        dynamic int8 quantization of the input, int8 weight rows, Q16 row scales

   Data is read in place from archived AppVars:
     LLOPW   layer-0 weights (layout in make_llama_op_appvars.py)
     LLOPIN  four input vectors, int32 Q16 [64]
     LLOPGO  expected int32 little-endian outputs: rmsnorm [64], wq matmul [64], w1 matmul [172] per input

   Results go to the ECLIPSE result block: mismatch counts per operation, the number of cases, and the FNV-1a 32
   hash of all produced output bytes (host must match). An arithmetic right shift of a negative int64 is checked
   first, because rmsnorm depends on it. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

_Static_assert(sizeof(long long) == 8, "int64 arithmetic is required by rmsnorm and matmul");

#define MODEL_DIMENSION 64
#define HIDDEN_DIMENSION 172
#define NUMBER_OF_CASES 4
#define RMSNORM_WEIGHT_FRACTIONAL_BITS 12
#define RMSNORM_EPSILON_Q32 42950LL
#define OUTPUT_BYTES_PER_CASE ((MODEL_DIMENSION + MODEL_DIMENSION + HIDDEN_DIMENSION) * 4)

/* Layout of LLOPW (must match make_llama_op_appvars.py). */
#define WEIGHTS_MAGIC_BYTES 4
#define WEIGHTS_RMS_OFFSET WEIGHTS_MAGIC_BYTES
#define WEIGHTS_WQ_OFFSET (WEIGHTS_RMS_OFFSET + MODEL_DIMENSION * 2)
#define WEIGHTS_WQ_SCALE_OFFSET (WEIGHTS_WQ_OFFSET + MODEL_DIMENSION * MODEL_DIMENSION)
#define WEIGHTS_W1_OFFSET (WEIGHTS_WQ_SCALE_OFFSET + MODEL_DIMENSION * 4)
#define WEIGHTS_W1_SCALE_OFFSET (WEIGHTS_W1_OFFSET + HIDDEN_DIMENSION * MODEL_DIMENSION)

static const volatile uint8_t *weights_bytes;
static const volatile uint8_t *input_bytes;
static const volatile uint8_t *expected_bytes;

static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

static int16_t read_int16_little_endian(const volatile uint8_t *bytes) {
    return (int16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8));
}

/* DUPLICATE_OF: calc/infer_mnist_int8_mlp/src/main.c:find_archived_appvar_payload */
static unsigned long long integer_square_root_floor(unsigned long long value) {
    unsigned long long root = 0;
    unsigned long long bit = 1ULL << 62;
    while (bit > value) {
        bit >>= 2;
    }
    while (bit != 0) {
        if (value >= root + bit) {
            value -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    return root;
}

/* out[i] = ((x[i] * inverse_q16) >> 16) * weight_q12[i] >> 12, with inverse from the Q32 mean of squares. */
static void rmsnorm_q16(const int32_t *input_q16, const volatile uint8_t *weight_q12_int16_le, int32_t *output_q16) {
    long long sum_of_squares = 0;
    for (unsigned int index = 0; index < MODEL_DIMENSION; index++) {
        sum_of_squares += (long long)input_q16[index] * (long long)input_q16[index];
    }
    long long mean_square_q32 = sum_of_squares / MODEL_DIMENSION + RMSNORM_EPSILON_Q32;
    long long root_mean_square_q16 = (long long)integer_square_root_floor((unsigned long long)mean_square_q32);
    if (root_mean_square_q16 < 1) {
        root_mean_square_q16 = 1;
    }
    long long inverse_q16 = (1LL << 32) / root_mean_square_q16;
    for (unsigned int index = 0; index < MODEL_DIMENSION; index++) {
        long long normalized_q16 = ((long long)input_q16[index] * inverse_q16) >> 16;
        long long weight_q12 = read_int16_little_endian(weight_q12_int16_le + index * 2);
        output_q16[index] = (int32_t)((normalized_q16 * weight_q12) >> RMSNORM_WEIGHT_FRACTIONAL_BITS);
    }
}

/* out[r] = (acc * activation_scale_q16 * row_scale_q16[r] + 2^15) >> 16, with an int8-quantized input vector. */
static void matmul_int8_q16(const int8_t *weight_rows, const volatile uint8_t *row_scales_int32_le,
                            unsigned int number_of_rows, unsigned int number_of_columns, const int32_t *input_q16,
                            int32_t *output_q16) {
    long long input_maximum = 0;
    for (unsigned int column = 0; column < number_of_columns; column++) {
        long long magnitude = input_q16[column] < 0 ? -(long long)input_q16[column] : (long long)input_q16[column];
        if (magnitude > input_maximum) {
            input_maximum = magnitude;
        }
    }
    if (input_maximum == 0) {
        for (unsigned int row = 0; row < number_of_rows; row++) {
            output_q16[row] = 0;
        }
        return;
    }
    long long activation_scale_q16 = (input_maximum + 63) / 127;
    if (activation_scale_q16 < 1) {
        activation_scale_q16 = 1;
    }
    static int8_t quantized_input_int8[HIDDEN_DIMENSION];
    for (unsigned int column = 0; column < number_of_columns; column++) {
        long long value = input_q16[column];
        long long magnitude = value < 0 ? -value : value;
        long long quantized_magnitude = (magnitude * 127 * 2 + input_maximum) / (2 * input_maximum);
        quantized_input_int8[column] = (int8_t)(value < 0 ? -quantized_magnitude : quantized_magnitude);
    }
    for (unsigned int row = 0; row < number_of_rows; row++) {
        const int8_t *weight_row = weight_rows + (unsigned long)row * number_of_columns;
        long accumulator = 0;
        for (unsigned int column = 0; column < number_of_columns; column++) {
            accumulator += (long)weight_row[column] * (long)quantized_input_int8[column];
        }
        long long row_scale_q16 = read_int32_little_endian(row_scales_int32_le + row * 4);
        long long scaled = ((long long)accumulator * activation_scale_q16 * row_scale_q16 + (1LL << 15)) >> 16;
        output_q16[row] = (int32_t)scaled;
    }
}

static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

int main(void) {
    eclipse_result_block_begin();

    if (!find_archived_appvar_payload("LLOPW", &weights_bytes) ||
        !find_archived_appvar_payload("LLOPIN", &input_bytes) ||
        !find_archived_appvar_payload("LLOPGO", &expected_bytes)) {
        eclipse_fatal_error("LLOP appvar not found", 0);
        return 1;
    }
    /* Fail fast if the archive payload convention differs from the one measured on the stand-in ROM. */
    if (weights_bytes[0] != 'L' || weights_bytes[1] != 'L' || weights_bytes[2] != 'O' || weights_bytes[3] != 'P') {
        eclipse_fatal_error("LLOPW magic mismatch: archive payload offset", 0);
        return 1;
    }

    /* Right shift of a negative int64 must be arithmetic (rmsnorm relies on it). */
    volatile long long minus_five = -5;
    if ((minus_five >> 1) != -3LL) {
        eclipse_fatal_error("negative int64 right shift is not arithmetic", 0);
        return 1;
    }

    const volatile uint8_t *rms_weight_bytes = weights_bytes + WEIGHTS_RMS_OFFSET;
    const int8_t *wq_rows = (const int8_t *)(weights_bytes + WEIGHTS_WQ_OFFSET);
    const volatile uint8_t *wq_scale_bytes = weights_bytes + WEIGHTS_WQ_SCALE_OFFSET;
    const int8_t *w1_rows = (const int8_t *)(weights_bytes + WEIGHTS_W1_OFFSET);
    const volatile uint8_t *w1_scale_bytes = weights_bytes + WEIGHTS_W1_SCALE_OFFSET;

    int32_t input_q16[MODEL_DIMENSION];
    int32_t rmsnorm_output[MODEL_DIMENSION];
    int32_t wq_output[MODEL_DIMENSION];
    int32_t w1_output[HIDDEN_DIMENSION];
    unsigned int rmsnorm_mismatch_count = 0;
    unsigned int wq_mismatch_count = 0;
    unsigned int w1_mismatch_count = 0;
    uint32_t produced_outputs_hash = 0x811C9DC5u;

    for (unsigned int case_index = 0; case_index < NUMBER_OF_CASES; case_index++) {
        for (unsigned int index = 0; index < MODEL_DIMENSION; index++) {
            input_q16[index] = read_int32_little_endian(input_bytes + (case_index * MODEL_DIMENSION + index) * 4);
        }
        const volatile uint8_t *expected_case = expected_bytes + case_index * OUTPUT_BYTES_PER_CASE;

        rmsnorm_q16(input_q16, rms_weight_bytes, rmsnorm_output);
        matmul_int8_q16(wq_rows, wq_scale_bytes, MODEL_DIMENSION, MODEL_DIMENSION, rmsnorm_output, wq_output);
        matmul_int8_q16(w1_rows, w1_scale_bytes, HIDDEN_DIMENSION, MODEL_DIMENSION, rmsnorm_output, w1_output);

        for (unsigned int index = 0; index < MODEL_DIMENSION; index++) {
            int32_t expected = read_int32_little_endian(expected_case + index * 4);
            if (rmsnorm_output[index] != expected) {
                rmsnorm_mismatch_count++;
            }
            produced_outputs_hash = fnv1a_32_update_with_int32_little_endian(produced_outputs_hash, rmsnorm_output[index]);
        }
        for (unsigned int index = 0; index < MODEL_DIMENSION; index++) {
            int32_t expected = read_int32_little_endian(expected_case + (MODEL_DIMENSION + index) * 4);
            if (wq_output[index] != expected) {
                wq_mismatch_count++;
            }
            produced_outputs_hash = fnv1a_32_update_with_int32_little_endian(produced_outputs_hash, wq_output[index]);
        }
        for (unsigned int index = 0; index < HIDDEN_DIMENSION; index++) {
            int32_t expected = read_int32_little_endian(expected_case + (2 * MODEL_DIMENSION + index) * 4);
            if (w1_output[index] != expected) {
                w1_mismatch_count++;
            }
            produced_outputs_hash = fnv1a_32_update_with_int32_little_endian(produced_outputs_hash, w1_output[index]);
        }
    }

    eclipse_result_block_record("cases_run", NUMBER_OF_CASES);
    eclipse_result_block_record("rms_mism", rmsnorm_mismatch_count);
    eclipse_result_block_record("wq_mism", wq_mismatch_count);
    eclipse_result_block_record("w1_mism", w1_mismatch_count);
    eclipse_result_block_record("outs_fnv1a32", produced_outputs_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
