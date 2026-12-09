/* calc/llama_op_test_rope_softmax_silu_kv/src/main.c
   P3-T05.4.2: program LLOP2 tests four stories260K operations on the calculator against the host integer reference.

   Operations (same order of operations as reference/integer_llama_reference.py):
     rope        _rotate_pairs: rotate (even, odd) pairs by the Q16 cos and sin of the position (head pair index mod 4)
     softmax     softmax_q16: subtract the max, exponent table lookup over [-16, 0], normalize to Q16
     silu        silu_q16: sigmoid table lookup over [-8, 8] (clamped), times x, >> 16
     kv          _store_kv: Q8 with rounding, saturated to int16, counted

   Data: LLO2TB (tables) is copied once into static arrays (about 12 KB, inside the static window).
   LLO2IN and LLO2GO are read in place from archived AppVars. Layouts are in make_llama_op2_appvars.py.
   Results: mismatch count per operation, cases run, and the FNV-1a 32 hash of all produced bytes (host must match). */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

_Static_assert(sizeof(long long) == 8, "int64 arithmetic is required");

#define ROPE_MAXIMUM_POSITIONS 128
#define ROPE_PAIRS_PER_HEAD 4
#define EXPONENT_TABLE_SIZE 1024
#define SIGMOID_TABLE_SIZE 1024
#define Q16_ONE 65536LL
#define SOFTMAX_LENGTH 40
#define SILU_LENGTH 64
#define KV_LENGTH 32
#define MODEL_DIMENSION 64
#define CASES_PER_OPERATION 4

#define TABLE_MAGIC_BYTES 4
#define TABLE_EXPONENT_OFFSET TABLE_MAGIC_BYTES
#define TABLE_SIGMOID_OFFSET (TABLE_EXPONENT_OFFSET + EXPONENT_TABLE_SIZE * 4)
#define TABLE_ROPE_COS_OFFSET (TABLE_SIGMOID_OFFSET + SIGMOID_TABLE_SIZE * 4)
#define TABLE_ROPE_SIN_OFFSET (TABLE_ROPE_COS_OFFSET + ROPE_MAXIMUM_POSITIONS * ROPE_PAIRS_PER_HEAD * 4)

#define INPUT_ROPE_RECORD_INT32S (1 + MODEL_DIMENSION)
#define INPUT_BYTES_ROPE (CASES_PER_OPERATION * INPUT_ROPE_RECORD_INT32S * 4)
#define INPUT_BYTES_SOFTMAX (CASES_PER_OPERATION * SOFTMAX_LENGTH * 4)
#define INPUT_BYTES_SILU (CASES_PER_OPERATION * SILU_LENGTH * 4)
#define OUTPUT_BYTES_ROPE (CASES_PER_OPERATION * MODEL_DIMENSION * 4)
#define OUTPUT_BYTES_SOFTMAX (CASES_PER_OPERATION * SOFTMAX_LENGTH * 4)
#define OUTPUT_BYTES_SILU (CASES_PER_OPERATION * SILU_LENGTH * 4)
#define OUTPUT_BYTES_KV (CASES_PER_OPERATION * (KV_LENGTH + 1) * 4)

static const volatile uint8_t *table_bytes;
static const volatile uint8_t *input_bytes;
static const volatile uint8_t *expected_bytes;

static int32_t exponent_table_q16[EXPONENT_TABLE_SIZE];
static int32_t sigmoid_table_q16[SIGMOID_TABLE_SIZE];
static int32_t rope_cos_q16[ROPE_MAXIMUM_POSITIONS][ROPE_PAIRS_PER_HEAD];
static int32_t rope_sin_q16[ROPE_MAXIMUM_POSITIONS][ROPE_PAIRS_PER_HEAD];

static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

/* DUPLICATE_OF: calc/llama_op_test_rmsnorm_matmul/src/main.c:find_archived_appvar_payload */
static void load_tables_from_archive(void) {
    for (unsigned int index = 0; index < EXPONENT_TABLE_SIZE; index++) {
        exponent_table_q16[index] = read_int32_little_endian(table_bytes + TABLE_EXPONENT_OFFSET + index * 4);
    }
    for (unsigned int index = 0; index < SIGMOID_TABLE_SIZE; index++) {
        sigmoid_table_q16[index] = read_int32_little_endian(table_bytes + TABLE_SIGMOID_OFFSET + index * 4);
    }
    for (unsigned int position = 0; position < ROPE_MAXIMUM_POSITIONS; position++) {
        for (unsigned int pair = 0; pair < ROPE_PAIRS_PER_HEAD; pair++) {
            unsigned int offset = (position * ROPE_PAIRS_PER_HEAD + pair) * 4;
            rope_cos_q16[position][pair] = read_int32_little_endian(table_bytes + TABLE_ROPE_COS_OFFSET + offset);
            rope_sin_q16[position][pair] = read_int32_little_endian(table_bytes + TABLE_ROPE_SIN_OFFSET + offset);
        }
    }
}

/* out: pairs (2i, 2i+1) rotated with the cos and sin of head pair index (i mod 4) at this position. */
static void rotate_pairs_q16(const int32_t *input_q16, unsigned int vector_length, unsigned int position,
                             int32_t *output_q16) {
    for (unsigned int pair = 0; pair < vector_length / 2; pair++) {
        unsigned int pair_head_index = pair % ROPE_PAIRS_PER_HEAD;
        long long cos_value = rope_cos_q16[position][pair_head_index];
        long long sin_value = rope_sin_q16[position][pair_head_index];
        long long even = input_q16[2 * pair];
        long long odd = input_q16[2 * pair + 1];
        output_q16[2 * pair] = (int32_t)((even * cos_value - odd * sin_value + (1LL << 15)) >> 16);
        output_q16[2 * pair + 1] = (int32_t)((even * sin_value + odd * cos_value + (1LL << 15)) >> 16);
    }
}

/* Same rule as softmax_q16: index from -delta (Q16), table reversed so index 0 is exp(0). */
static void softmax_q16(const int32_t *scores_q16, unsigned int number_of_scores, int32_t *weights_q16) {
    long long maximum = scores_q16[0];
    for (unsigned int index = 1; index < number_of_scores; index++) {
        if (scores_q16[index] > maximum) {
            maximum = scores_q16[index];
        }
    }
    long long exponentials[SOFTMAX_LENGTH];
    long long total = 0;
    for (unsigned int index = 0; index < number_of_scores; index++) {
        long long negative_delta = maximum - scores_q16[index];
        /* (-16 * -Q16_ONE // 2) = 524288 and -(-16) * Q16_ONE = 1048576, as in the reference. */
        long long table_index_float = (negative_delta * (EXPONENT_TABLE_SIZE - 1) + 524288LL) / 1048576LL;
        if (table_index_float >= EXPONENT_TABLE_SIZE) {
            exponentials[index] = 0;
        } else {
            long long reversed_index = (EXPONENT_TABLE_SIZE - 1) - table_index_float;
            exponentials[index] = exponent_table_q16[reversed_index];
        }
        total += exponentials[index];
    }
    for (unsigned int index = 0; index < number_of_scores; index++) {
        weights_q16[index] = (int32_t)((exponentials[index] << 16) / total);
    }
}

/* Sigmoid table index over [-8, 8]. A negative numerator means index 0 after the clip, so C's truncation is harmless. */
static void silu_q16(const int32_t *input_q16, unsigned int number_of_values, int32_t *output_q16) {
    const long long half_range_q16 = 8 * Q16_ONE;
    for (unsigned int index = 0; index < number_of_values; index++) {
        long long shifted_numerator = ((long long)input_q16[index] + half_range_q16) * (SIGMOID_TABLE_SIZE - 1) + half_range_q16;
        long long table_index = shifted_numerator < 0 ? 0 : shifted_numerator / (2 * half_range_q16);
        if (table_index > SIGMOID_TABLE_SIZE - 1) {
            table_index = SIGMOID_TABLE_SIZE - 1;
        }
        long long sigmoid_q16 = sigmoid_table_q16[table_index];
        output_q16[index] = (int32_t)(((long long)input_q16[index] * sigmoid_q16) >> 16);
    }
}

/* Q8 with rounding, saturated to int16. Returns the number of saturated entries. */
static int32_t store_kv_q8_saturating(const int32_t *input_q16, unsigned int vector_length, int32_t *clipped_q8) {
    int32_t saturated_count = 0;
    for (unsigned int index = 0; index < vector_length; index++) {
        long long q8 = ((long long)input_q16[index] + 128) >> 8;
        long long clipped = q8;
        if (clipped < -32768) {
            clipped = -32768;
        }
        if (clipped > 32767) {
            clipped = 32767;
        }
        if (clipped != q8) {
            saturated_count++;
        }
        clipped_q8[index] = (int32_t)clipped;
    }
    return saturated_count;
}

static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

/* Compares produced values with the expected block that starts at expected_offset_bytes, updates the hash. */
static unsigned int compare_and_hash(const int32_t *produced, unsigned int count, unsigned int expected_offset_bytes,
                                     uint32_t *hash_value) {
    unsigned int mismatches = 0;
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
    if (!find_archived_appvar_payload("LLO2TB", &table_bytes) ||
        !find_archived_appvar_payload("LLO2IN", &input_bytes) ||
        !find_archived_appvar_payload("LLO2GO", &expected_bytes)) {
        eclipse_fatal_error("LLO2 appvar not found", 0);
        return 1;
    }
    if (table_bytes[0] != 'L' || table_bytes[1] != 'L' || table_bytes[2] != 'O' || table_bytes[3] != '2') {
        eclipse_fatal_error("LLO2TB magic mismatch: archive payload offset", 0);
        return 1;
    }
    load_tables_from_archive();

    static int32_t rope_output[MODEL_DIMENSION];
    static int32_t softmax_output[SOFTMAX_LENGTH];
    static int32_t silu_output[SILU_LENGTH];
    static int32_t kv_output[KV_LENGTH];
    static int32_t softmax_input[SOFTMAX_LENGTH];
    static int32_t silu_input[SILU_LENGTH];
    static int32_t kv_input[KV_LENGTH];
    static int32_t rope_input[MODEL_DIMENSION];

    uint32_t produced_outputs_hash = 0x811C9DC5u;
    unsigned int rope_mismatches = 0;
    unsigned int softmax_mismatches = 0;
    unsigned int silu_mismatches = 0;
    unsigned int kv_mismatches = 0;
    int32_t kv_saturated_entries_produced = 0;

    /* Byte offsets of each block inside LLO2IN and LLO2GO (see make_llama_op2_appvars.py). */
    const unsigned int input_rope_base = 0;
    const unsigned int input_softmax_base = INPUT_BYTES_ROPE;
    const unsigned int input_silu_base = input_softmax_base + INPUT_BYTES_SOFTMAX;
    const unsigned int input_kv_base = input_silu_base + INPUT_BYTES_SILU;
    const unsigned int expected_rope_base = 0;
    const unsigned int expected_softmax_base = OUTPUT_BYTES_ROPE;
    const unsigned int expected_silu_base = expected_softmax_base + OUTPUT_BYTES_SOFTMAX;
    const unsigned int expected_kv_base = expected_silu_base + OUTPUT_BYTES_SILU;

    for (unsigned int case_index = 0; case_index < CASES_PER_OPERATION; case_index++) {
        const volatile uint8_t *record = input_bytes + input_rope_base + case_index * INPUT_ROPE_RECORD_INT32S * 4;
        unsigned int position = (unsigned int)read_int32_little_endian(record);
        if (position >= ROPE_MAXIMUM_POSITIONS) {
            eclipse_fatal_error("rope position outside table", position);
            return 1;
        }
        for (unsigned int index = 0; index < MODEL_DIMENSION; index++) {
            rope_input[index] = read_int32_little_endian(record + 4 + index * 4);
        }
        rotate_pairs_q16(rope_input, MODEL_DIMENSION, position, rope_output);
        rope_mismatches += compare_and_hash(rope_output, MODEL_DIMENSION,
                                            expected_rope_base + case_index * MODEL_DIMENSION * 4,
                                            &produced_outputs_hash);
    }

    for (unsigned int case_index = 0; case_index < CASES_PER_OPERATION; case_index++) {
        for (unsigned int index = 0; index < SOFTMAX_LENGTH; index++) {
            softmax_input[index] = read_int32_little_endian(input_bytes + input_softmax_base +
                                                            (case_index * SOFTMAX_LENGTH + index) * 4);
        }
        softmax_q16(softmax_input, SOFTMAX_LENGTH, softmax_output);
        softmax_mismatches += compare_and_hash(softmax_output, SOFTMAX_LENGTH,
                                               expected_softmax_base + case_index * SOFTMAX_LENGTH * 4,
                                               &produced_outputs_hash);
    }

    for (unsigned int case_index = 0; case_index < CASES_PER_OPERATION; case_index++) {
        for (unsigned int index = 0; index < SILU_LENGTH; index++) {
            silu_input[index] = read_int32_little_endian(input_bytes + input_silu_base + (case_index * SILU_LENGTH + index) * 4);
        }
        silu_q16(silu_input, SILU_LENGTH, silu_output);
        silu_mismatches += compare_and_hash(silu_output, SILU_LENGTH, expected_silu_base + case_index * SILU_LENGTH * 4,
                                            &produced_outputs_hash);
    }

    for (unsigned int case_index = 0; case_index < CASES_PER_OPERATION; case_index++) {
        for (unsigned int index = 0; index < KV_LENGTH; index++) {
            kv_input[index] = read_int32_little_endian(input_bytes + input_kv_base + (case_index * KV_LENGTH + index) * 4);
        }
        int32_t saturated = store_kv_q8_saturating(kv_input, KV_LENGTH, kv_output);
        const unsigned int expected_case_base = expected_kv_base + case_index * (KV_LENGTH + 1) * 4;
        kv_mismatches += compare_and_hash(kv_output, KV_LENGTH, expected_case_base, &produced_outputs_hash);
        produced_outputs_hash = fnv1a_32_update_with_int32_little_endian(produced_outputs_hash, saturated);
        int32_t expected_saturated = read_int32_little_endian(expected_bytes + expected_case_base + KV_LENGTH * 4);
        kv_saturated_entries_produced += saturated;
        if (saturated != expected_saturated) {
            kv_mismatches++;
        }
    }

    eclipse_result_block_record("cases_run", CASES_PER_OPERATION * 4);
    eclipse_result_block_record("rope_mism", rope_mismatches);
    eclipse_result_block_record("softmax_mism", softmax_mismatches);
    eclipse_result_block_record("silu_mism", silu_mismatches);
    eclipse_result_block_record("kv_mism", kv_mismatches);
    eclipse_result_block_record("kv_sat_count", (uint32_t)kv_saturated_entries_produced);
    eclipse_result_block_record("outs_fnv1a32", produced_outputs_hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
