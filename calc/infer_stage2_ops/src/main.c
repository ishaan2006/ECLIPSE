/* calc/infer_stage2_ops/src/main.c
   P5-T01.3.3: program S2OPS runs the four non-matmul Stage 2 operations on the calculator against the host integer
   reference (golden/stage2_ops, bit-exact). Same order of operations as reference/integer_llama_reference.py and
   reference/stage2_ternary_llama_reference.py:

     rmsnorm_q16   sum of squares (int64) / 256 + Q32 epsilon, integer square root, reciprocal, Q12 weight
     rotate_pairs  Q16 rotation of (even, odd) pairs; head pair index = pair mod 16 (head size 32)
     softmax_q16   subtract the max, exp table over [-16, 0] (archived), normalize to Q16; 128 scores
     silu SwiGLU   (silu(gate) * up) >> 16, sigmoid table over [-8, 8] (archived), 640 values

   AppVars (archived, read in place; layouts in make_stage2_ops_appvars.py):
     S2OPIN  inputs, S2OPTB  exp and sigmoid tables, S2OPGO  expected outputs.
   Results: rms_mism, rope_mism, smax_mism, silu_mism (mismatching values per op), and per-op FNV-1a 32 hashes of the
   produced outputs (the host must match each). */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

_Static_assert(sizeof(long long) == 8, "int64 arithmetic is required");

#define RMS_LENGTH 256
#define RMSNORM_EPSILON_Q32 42950LL
#define RMSNORM_WEIGHT_FRACTIONAL_BITS 12
#define ROPE_LENGTH 256
#define ROPE_PAIRS_PER_HEAD 16
#define SOFTMAX_LENGTH 128
#define SILU_LENGTH 640
#define EXPONENT_TABLE_SIZE 1024
#define SIGMOID_TABLE_SIZE 1024
#define Q16_ONE 65536LL

/* S2OPIN byte offsets */
#define IN_RMS_X_OFFSET 0
#define IN_RMS_WEIGHT_OFFSET 1024
#define IN_ROPE_X_OFFSET 1536
#define IN_ROPE_COS_OFFSET 2560
#define IN_ROPE_SIN_OFFSET 2624
#define IN_SOFTMAX_OFFSET 2688
#define IN_SILU_GATE_OFFSET 3200
#define IN_SILU_UP_OFFSET 5760
/* S2OPTB byte offsets */
#define TABLE_EXPONENT_OFFSET 0
#define TABLE_SIGMOID_OFFSET 4096
/* S2OPGO byte offsets */
#define GO_RMS_OFFSET 0
#define GO_ROPE_OFFSET 1024
#define GO_SOFTMAX_OFFSET 2048
#define GO_SILU_OFFSET 2560

static const volatile uint8_t *input_bytes;
static const volatile uint8_t *table_bytes;
static const volatile uint8_t *expected_bytes;

static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

static int16_t read_int16_little_endian(const volatile uint8_t *bytes) {
    return (int16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8));
}

/* DUPLICATE_OF: calc/llama_op_test_rmsnorm_matmul/src/main.c:integer_square_root_floor */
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

/* DUPLICATE_OF: calc/llama_op_test_rmsnorm_matmul/src/main.c:rmsnorm_q16 (length 256 here) */
static void rmsnorm_q16(const int32_t *input_q16, const volatile uint8_t *weight_q12_int16_le, int32_t *output_q16) {
    long long sum_of_squares = 0;
    for (unsigned int index = 0; index < RMS_LENGTH; index++) {
        sum_of_squares += (long long)input_q16[index] * (long long)input_q16[index];
    }
    long long mean_square_q32 = sum_of_squares / RMS_LENGTH + RMSNORM_EPSILON_Q32;
    long long root_mean_square_q16 = (long long)integer_square_root_floor((unsigned long long)mean_square_q32);
    if (root_mean_square_q16 < 1) {
        root_mean_square_q16 = 1;
    }
    long long inverse_q16 = (1LL << 32) / root_mean_square_q16;
    for (unsigned int index = 0; index < RMS_LENGTH; index++) {
        long long normalized_q16 = ((long long)input_q16[index] * inverse_q16) >> 16;
        long long weight_q12 = read_int16_little_endian(weight_q12_int16_le + index * 2);
        output_q16[index] = (int32_t)((normalized_q16 * weight_q12) >> RMSNORM_WEIGHT_FRACTIONAL_BITS);
    }
}

/* Rotates (even, odd) pairs with the cos and sin of pair mod 16 (rotate_pairs_q16 in the reference). */
static void rotate_pairs_q16(const int32_t *input_q16, const int32_t *cos_row_q16, const int32_t *sin_row_q16,
                             int32_t *output_q16) {
    for (unsigned int pair = 0; pair < ROPE_LENGTH / 2; pair++) {
        unsigned int pair_head_index = pair % ROPE_PAIRS_PER_HEAD;
        long long cos_value = cos_row_q16[pair_head_index];
        long long sin_value = sin_row_q16[pair_head_index];
        long long even = input_q16[2 * pair];
        long long odd = input_q16[2 * pair + 1];
        output_q16[2 * pair] = (int32_t)((even * cos_value - odd * sin_value + (1LL << 15)) >> 16);
        output_q16[2 * pair + 1] = (int32_t)((even * sin_value + odd * cos_value + (1LL << 15)) >> 16);
    }
}

/* DUPLICATE_OF: calc/llama_op_test_rope_softmax_silu_kv/src/main.c:softmax_q16 (length 128, archived table) */
static void softmax_q16(const int32_t *scores_q16, int32_t *weights_q16) {
    long long maximum = scores_q16[0];
    for (unsigned int index = 1; index < SOFTMAX_LENGTH; index++) {
        if (scores_q16[index] > maximum) {
            maximum = scores_q16[index];
        }
    }
    long long exponentials[SOFTMAX_LENGTH];
    long long total = 0;
    for (unsigned int index = 0; index < SOFTMAX_LENGTH; index++) {
        long long negative_delta = maximum - scores_q16[index];
        /* (-16 * -Q16_ONE // 2) = 524288 and -(-16) * Q16_ONE = 1048576, as in the reference. */
        long long table_index_float = (negative_delta * (EXPONENT_TABLE_SIZE - 1) + 524288LL) / 1048576LL;
        if (table_index_float >= EXPONENT_TABLE_SIZE) {
            exponentials[index] = 0;
        } else {
            long long reversed_index = (EXPONENT_TABLE_SIZE - 1) - table_index_float;
            exponentials[index] = read_int32_little_endian(table_bytes + TABLE_EXPONENT_OFFSET + 4 * reversed_index);
        }
        total += exponentials[index];
    }
    if (total <= 0) {
        eclipse_fatal_error("softmax total is not positive", (uint32_t)total);
    }
    for (unsigned int index = 0; index < SOFTMAX_LENGTH; index++) {
        weights_q16[index] = (int32_t)((exponentials[index] << 16) / total);
    }
}

/* SwiGLU hidden: silu(gate) = (gate * sigmoid(gate)) >> 16, then times up, >> 16 (reference: (silu_q16(gate) * up) >> 16). */
static void swiglu_hidden_q16(const int32_t *gate_q16, const int32_t *up_q16, int32_t *hidden_q16) {
    const long long half_range_q16 = 8 * Q16_ONE;
    for (unsigned int index = 0; index < SILU_LENGTH; index++) {
        long long shifted_numerator = ((long long)gate_q16[index] + half_range_q16) * (SIGMOID_TABLE_SIZE - 1) + half_range_q16;
        long long table_index = shifted_numerator < 0 ? 0 : shifted_numerator / (2 * half_range_q16);
        if (table_index > SIGMOID_TABLE_SIZE - 1) {
            table_index = SIGMOID_TABLE_SIZE - 1;
        }
        long long sigmoid_q16 = read_int32_little_endian(table_bytes + TABLE_SIGMOID_OFFSET + 4 * table_index);
        long long silu_q16 = ((long long)gate_q16[index] * sigmoid_q16) >> 16;
        hidden_q16[index] = (int32_t)((silu_q16 * up_q16[index]) >> 16);
    }
}

static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

/* DUPLICATE_OF: calc/llama_op_test_rope_softmax_silu_kv/src/main.c:compare_and_hash */
static unsigned int compare_block_and_hash(const int32_t *produced, unsigned int count, unsigned int expected_offset_bytes,
                                           uint32_t *hash_value) {
    unsigned int mismatches = 0;
    *hash_value = 0x811C9DC5u;
    for (unsigned int index = 0; index < count; index++) {
        int32_t expected = read_int32_little_endian(expected_bytes + expected_offset_bytes + index * 4);
        if (produced[index] != expected) {
            mismatches++;
        }
        *hash_value = fnv1a_32_update_with_int32_little_endian(*hash_value, produced[index]);
    }
    return mismatches;
}

int main(void) {
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload("S2OPIN", &input_bytes) || !find_archived_appvar_payload("S2OPTB", &table_bytes) ||
        !find_archived_appvar_payload("S2OPGO", &expected_bytes)) {
        eclipse_fatal_error("S2OPS appvar not found", 0);
        return 1;
    }

    static int32_t rms_input[RMS_LENGTH];
    static int32_t rms_output[RMS_LENGTH];
    static int32_t rope_input[ROPE_LENGTH];
    static int32_t rope_cos_row[ROPE_PAIRS_PER_HEAD];
    static int32_t rope_sin_row[ROPE_PAIRS_PER_HEAD];
    static int32_t rope_output[ROPE_LENGTH];
    static int32_t softmax_input[SOFTMAX_LENGTH];
    static int32_t softmax_output[SOFTMAX_LENGTH];
    static int32_t silu_gate[SILU_LENGTH];
    static int32_t silu_up[SILU_LENGTH];
    static int32_t silu_output[SILU_LENGTH];

    for (unsigned int index = 0; index < RMS_LENGTH; index++) {
        rms_input[index] = read_int32_little_endian(input_bytes + IN_RMS_X_OFFSET + 4 * index);
    }
    rmsnorm_q16(rms_input, input_bytes + IN_RMS_WEIGHT_OFFSET, rms_output);
    uint32_t rms_hash = 0;
    unsigned int rms_mismatches = compare_block_and_hash(rms_output, RMS_LENGTH, GO_RMS_OFFSET, &rms_hash);

    for (unsigned int index = 0; index < ROPE_LENGTH; index++) {
        rope_input[index] = read_int32_little_endian(input_bytes + IN_ROPE_X_OFFSET + 4 * index);
    }
    for (unsigned int index = 0; index < ROPE_PAIRS_PER_HEAD; index++) {
        rope_cos_row[index] = read_int32_little_endian(input_bytes + IN_ROPE_COS_OFFSET + 4 * index);
        rope_sin_row[index] = read_int32_little_endian(input_bytes + IN_ROPE_SIN_OFFSET + 4 * index);
    }
    rotate_pairs_q16(rope_input, rope_cos_row, rope_sin_row, rope_output);
    uint32_t rope_hash = 0;
    unsigned int rope_mismatches = compare_block_and_hash(rope_output, ROPE_LENGTH, GO_ROPE_OFFSET, &rope_hash);

    for (unsigned int index = 0; index < SOFTMAX_LENGTH; index++) {
        softmax_input[index] = read_int32_little_endian(input_bytes + IN_SOFTMAX_OFFSET + 4 * index);
    }
    softmax_q16(softmax_input, softmax_output);
    uint32_t softmax_hash = 0;
    unsigned int softmax_mismatches = compare_block_and_hash(softmax_output, SOFTMAX_LENGTH, GO_SOFTMAX_OFFSET, &softmax_hash);

    for (unsigned int index = 0; index < SILU_LENGTH; index++) {
        silu_gate[index] = read_int32_little_endian(input_bytes + IN_SILU_GATE_OFFSET + 4 * index);
        silu_up[index] = read_int32_little_endian(input_bytes + IN_SILU_UP_OFFSET + 4 * index);
    }
    swiglu_hidden_q16(silu_gate, silu_up, silu_output);
    uint32_t silu_hash = 0;
    unsigned int silu_mismatches = compare_block_and_hash(silu_output, SILU_LENGTH, GO_SILU_OFFSET, &silu_hash);

    eclipse_result_block_record("rms_mism", rms_mismatches);
    eclipse_result_block_record("rope_mism", rope_mismatches);
    eclipse_result_block_record("smax_mism", softmax_mismatches);
    eclipse_result_block_record("silu_mism", silu_mismatches);
    eclipse_result_block_record("rms_fnv1a32", rms_hash);
    eclipse_result_block_record("rope_fnv1a32", rope_hash);
    eclipse_result_block_record("smax_fnv1a32", softmax_hash);
    eclipse_result_block_record("silu_fnv1a32", silu_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
