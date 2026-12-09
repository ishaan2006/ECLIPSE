/* calc/infer_stage2_forward/src/main.c
   P5-T01.4.2: program S2MIX runs one Stage 2 forward pass (token BOS at position 0) through the six ternary layers
   and hashes the 1024 logits. The host integer reference (reference/stage2_ternary_llama_reference.py,
   Stage2IntegerLlama.forward) defines every value; golden/stage2/manifest.json holds the expected hash.

   Same operation order as the reference:
     embedding row (int8 code * Q16 row scale), then per layer:
       rmsnorm, ternary LUT dense wq, wk, wv, rotate pairs (q and k), KV quantization (int8 codes, int32 Q16 step),
       attention over positions 0..p (score, softmax, weighted sum), ternary LUT dense wo, residual,
       rmsnorm, ternary LUT dense w1 and w3, SwiGLU hidden, ternary LUT dense w2, residual;
     final rmsnorm, then tied-embedding logits with dynamic int8 input quantization.

   AppVars (archived, read in place; names and offsets from stage2_weight_layout.h, built by
   compiler/pack_stage2_ir_into_appvars.py): ECSW00..ECSW41, ECSE0..ECSE7, ECSN, ECSR, ECST.
   Results: logit_fnv_p0 (FNV-1a 32 over the logits as little-endian int32), argmax_p0 (first maximum wins). */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include <sys/timers.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../infer_stage2_forward/src/stage2_weight_layout.h"
#include "stage2_mixed_layout.h"

_Static_assert(sizeof(long long) == 8, "int64 arithmetic is required");

#define BEGINNING_OF_SEQUENCE_TOKEN_ID 1
#define HEAD_SIZE 32
#define KV_DIMENSION (STAGE2_N_KV_HEADS * HEAD_SIZE)
#define KV_MULTIPLIER (STAGE2_N_HEADS / STAGE2_N_KV_HEADS)
#define ROPE_PAIRS_PER_HEAD (HEAD_SIZE / 2)
#define Q16_ONE 65536LL
#define RMSNORM_EPSILON_Q32 42950LL
#define RMSNORM_WEIGHT_FRACTIONAL_BITS 12
#define RECIPROCAL_SQRT_HEAD_SIZE_Q16 11585LL /* round(65536 / sqrt(32)) */
#define ATTENTION_DOT_BOUND (1LL << 46)       /* 2^46 * 11585 < 2^60: the score product cannot overflow int64 */
#define SIXTEEN_BIT_ROUNDING (1LL << 15)
#define THIRTY_TWO_BIT_ROUNDING (1LL << 31)
#define INT8_CODE_MAXIMUM 127
#define LUT_GROUP_INPUTS 4
#define SCALE_BLOCK_INPUTS 128
#define GROUPS_PER_SCALE_BLOCK (SCALE_BLOCK_INPUTS / LUT_GROUP_INPUTS)
#define SUBSET_MASKS 16
#define MAXIMUM_LUT_GROUPS (STAGE2_HIDDEN_DIM / LUT_GROUP_INPUTS)
#define EXPONENT_TABLE_SIZE 1024
#define SIGMOID_TABLE_SIZE 1024
#define SIGMOID_HALF_RANGE_Q16 (8 * Q16_ONE)
#define EMBEDDING_CODE_BYTES_PER_ROW STAGE2_DIM
#define NORM_VECTOR_BYTES (2 * STAGE2_DIM)
#define NORM_FINAL_INDEX (2 * STAGE2_N_LAYERS)
#define LAYER_MATRIX_SLOTS 7
#define SLOT_WQ 0
#define SLOT_WK 1
#define SLOT_WV 2
#define SLOT_WO 3
#define SLOT_W1 4
#define SLOT_W2 5
#define SLOT_W3 6
#define PACKED_WEIGHTS_OFFSET_BYTES 4
#define INVALID_PACKED_BYTE_MARKER 0xFFu
#define MAXIMUM_POSITIONS STAGE2_MAXIMUM_POSITIONS

static const volatile uint8_t *matrix_payloads[STAGE2_MATRIX_APPVAR_COUNT];
static const volatile uint8_t *embedding_payloads[STAGE2_EMBEDDING_APPVAR_COUNT];
static const volatile uint8_t *norm_payload;
static const volatile uint8_t *rope_payload;
static const volatile uint8_t *table_payload;

/* KV cache: int8 codes per vector, int32 Q16 step per vector (reference: quantize_kv_vector_to_int8_with_int32_q16_step).
   The code arrays (2 x 98,304 bytes at 128 positions) do not fit the static .bss window (about 60.7 KB, see
   DECISIONS.md P5-T01.4.2), so they live in the VRAM region 0xD40000..0xD5FFFF, which the program never draws to.
   Every entry is written at its position before it is read, so the initial VRAM contents do not matter. */
#define KEY_CODES_BASE_ADDRESS 0xD40000u
#define VALUE_CODES_BASE_ADDRESS (KEY_CODES_BASE_ADDRESS + STAGE2_N_LAYERS * MAXIMUM_POSITIONS * KV_DIMENSION)
static int8_t (*const key_codes)[MAXIMUM_POSITIONS][KV_DIMENSION] =
    (int8_t (*)[MAXIMUM_POSITIONS][KV_DIMENSION])KEY_CODES_BASE_ADDRESS;
static int8_t (*const value_codes)[MAXIMUM_POSITIONS][KV_DIMENSION] =
    (int8_t (*)[MAXIMUM_POSITIONS][KV_DIMENSION])VALUE_CODES_BASE_ADDRESS;
static int32_t key_steps_q16[STAGE2_N_LAYERS][MAXIMUM_POSITIONS];
static int32_t value_steps_q16[STAGE2_N_LAYERS][MAXIMUM_POSITIONS];

static uint8_t plus_and_minus_masks_by_packed_byte[256]; /* low nibble: plus mask, high nibble: minus mask */
static int32_t lut_input_int8[STAGE2_HIDDEN_DIM];
static int32_t subset_sum_tables[MAXIMUM_LUT_GROUPS][SUBSET_MASKS];

static int32_t residual_q16[STAGE2_DIM];
static int32_t normed_q16[STAGE2_DIM];
static int32_t query_q16[STAGE2_DIM];
static int32_t key_q16[KV_DIMENSION];
static int32_t value_q16[KV_DIMENSION];
static int32_t attended_q16[STAGE2_DIM];
static int32_t projection_q16[STAGE2_DIM];
static int32_t gate_q16[STAGE2_HIDDEN_DIM];
static int32_t up_q16[STAGE2_HIDDEN_DIM];
static int32_t hidden_q16[STAGE2_HIDDEN_DIM];
static int32_t logits_q16[STAGE2_VOCAB_SIZE];
static long long attention_scores_q16[MAXIMUM_POSITIONS];
static long long attention_weights_q16[MAXIMUM_POSITIONS];
static long long attention_coefficients_q32[MAXIMUM_POSITIONS];
static long long softmax_exponentials[MAXIMUM_POSITIONS];

#ifdef E028_PROFILE
#define PROFILE_REPETITIONS 31
#define PROFILE_CATEGORY_COUNT 10
#define PROFILE_EMBEDDING 0
#define PROFILE_RMSNORM 1
#define PROFILE_REQUANTIZATION 2
#define PROFILE_INT8_DOT 3
#define PROFILE_TERNARY_KERNEL 4
#define PROFILE_ATTENTION 5
#define PROFILE_MLP_LINEAR 6
#define PROFILE_PROJECTION_LINEAR 7
#define PROFILE_OUTPUT_HEAD 8
#define PROFILE_TOTAL 9
static uint32_t profile_current[PROFILE_CATEGORY_COUNT];
static uint32_t profile_samples[PROFILE_CATEGORY_COUNT][PROFILE_REPETITIONS];
static uint32_t profile_last_timer_value;

static void profile_start_timer(void) {
    timer_Disable(2);
    timer_Set(2, 0);
    timer_Enable(2, TIMER_32K, TIMER_NOINT, TIMER_UP);
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
}

static uint32_t profile_elapsed_since_last_mark(void) {
    uint32_t current_timer_value = timer_GetSafe(2, TIMER_UP);
    uint32_t elapsed_ticks = current_timer_value - profile_last_timer_value;
    profile_last_timer_value = current_timer_value;
    return elapsed_ticks;
}

static void profile_add_linear_component(unsigned int matrix_index, unsigned int elapsed_ticks) {
    unsigned int matrix_slot = matrix_index % LAYER_MATRIX_SLOTS;
    if (matrix_slot == SLOT_W1 || matrix_slot == SLOT_W2 || matrix_slot == SLOT_W3) {
        profile_current[PROFILE_MLP_LINEAR] += elapsed_ticks;
    } else {
        profile_current[PROFILE_PROJECTION_LINEAR] += elapsed_ticks;
    }
}

#define PROFILED_CALL(category, expression) do { \
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP); \
    expression; \
    profile_current[category] += profile_elapsed_since_last_mark(); \
} while (0)
#endif

static int32_t read_int32_little_endian(const volatile uint8_t *bytes) {
    return (int32_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
                     ((uint32_t)bytes[3] << 24));
}

static uint16_t read_uint16_little_endian(const volatile uint8_t *bytes) {
    return (uint16_t)((uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8));
}

static int16_t read_int16_little_endian(const volatile uint8_t *bytes) {
    return (int16_t)read_uint16_little_endian(bytes);
}

/* Fails fast unless the value fits the signed 32-bit range (the reference's check_fits_in_int32). */
static int32_t checked_int32(long long value) {
    if (value > 2147483647LL || value < -2147483647LL - 1LL) {
        eclipse_fatal_error("value exceeds int32", (uint32_t)(value & 0xFFFFFFFFLL));
    }
    return (int32_t)value;
}

static void build_plus_and_minus_mask_table(void) {
    for (unsigned int packed_value = 0; packed_value < 256; packed_value++) {
        unsigned int plus_mask = 0;
        unsigned int minus_mask = 0;
        bool has_invalid_slot = false;
        for (unsigned int slot = 0; slot < LUT_GROUP_INPUTS; slot++) {
            unsigned int slot_value = (packed_value >> (2 * slot)) & 3u;
            if (slot_value == 1u) {
                plus_mask |= 1u << slot;
            } else if (slot_value == 2u) {
                minus_mask |= 1u << slot;
            } else if (slot_value == 3u) {
                has_invalid_slot = true;
            }
        }
        plus_and_minus_masks_by_packed_byte[packed_value] =
            has_invalid_slot ? (uint8_t)INVALID_PACKED_BYTE_MARKER : (uint8_t)(plus_mask | (minus_mask << 4));
    }
}

/* DUPLICATE_OF: calc/infer_stage2_ternary_ops/src/main.c:quantize_input_q16_to_int8_codes (length as argument).
   Returns the real value of one int8 step in Q16 units (1 for an all-zero vector). */
static long long quantize_q16_to_int8_codes(const int32_t *input_q16, unsigned int length, int32_t *codes_out) {
    unsigned long long maximum_absolute = 0;
    for (unsigned int index = 0; index < length; index++) {
        long long value = input_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        if (absolute > maximum_absolute) {
            maximum_absolute = absolute;
        }
    }
    if (maximum_absolute == 0) {
        for (unsigned int index = 0; index < length; index++) {
            codes_out[index] = 0;
        }
        return 1;
    }
    for (unsigned int index = 0; index < length; index++) {
        long long value = input_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        long long magnitude = (long long)((absolute * 127ULL * 2ULL + maximum_absolute) / (2ULL * maximum_absolute));
        if (magnitude > INT8_CODE_MAXIMUM) {
            eclipse_fatal_error("int8 input code exceeds 127", (uint32_t)magnitude);
        }
        codes_out[index] = (int32_t)(value < 0 ? -magnitude : magnitude);
    }
    long long activation_scale_q16 = (long long)((maximum_absolute + 63ULL) / 127ULL);
    return activation_scale_q16 < 1 ? 1 : activation_scale_q16;
}

/* Subset-sum table per group of 4 inputs: table[group][mask] = sum of lut_input_int8 over the bits set in mask. */
static void build_subset_sum_tables(unsigned int number_of_groups) {
    for (unsigned int group = 0; group < number_of_groups; group++) {
        subset_sum_tables[group][0] = 0;
        for (unsigned int mask = 1; mask < SUBSET_MASKS; mask++) {
            unsigned int lowest_set_bit = 0;
            while (((mask >> lowest_set_bit) & 1u) == 0u) {
                lowest_set_bit++;
            }
            subset_sum_tables[group][mask] =
                subset_sum_tables[group][mask & (mask - 1u)] + lut_input_int8[LUT_GROUP_INPUTS * group + lowest_set_bit];
        }
    }
}

/* Ternary LUT dense layer (reference: run_ternary_linear_with_group_scales_q16). matrix_index = 7 * layer + slot. */
/* P4-T11.4.3: INT8 row-scale matrices of the E024 mix. Arithmetic = I8ROWS (calc/infer_int8_row_scale_layer):
   the MLT dot product of (code + 128) with (activation code + 128) in 128-input chunks, then
   accumulator = total - 128 * (sum of activation codes + row code sum), output = (acc * row_scale_q24 * act + 2^23) >> 24.
   The MLT symbols below are read by asm/dot_row_mlt.s (shared with the INT8 MLP program). */
const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);

#define INT8_ZERO_POINT 128
#define INT8_ROW_SCALE_FRACTION_BITS 24
#define INT8_CHUNK_MAGIC_BYTES 4
#define DOT_CHUNK_INPUTS 128
static const volatile uint8_t *int8_chunk_payloads[MIX_INT8_CHUNK_COUNT];
static uint8_t int8_activation_uint8[STAGE2_HIDDEN_DIM];

static uint32_t read_uint32_little_endian_from_volatile(const volatile uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static void run_int8_row_scale_linear_q16(const int32_t *input_q16, unsigned int input_features, unsigned int matrix_index,
                                          unsigned int output_features, int32_t *output_q16) {
    unsigned int rows_per_chunk = mix_matrix_rows_per_int8_chunk[matrix_index];
    unsigned int first_chunk_index = mix_matrix_first_int8_chunk[matrix_index];
#ifdef E028_PROFILE
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
    long long activation_scale_q16 = quantize_q16_to_int8_codes(input_q16, input_features, lut_input_int8);
    unsigned long long activation_uint8_sum = 0;
    for (unsigned int input_index = 0; input_index < input_features; input_index++) {
        int8_activation_uint8[input_index] = (uint8_t)(lut_input_int8[input_index] + INT8_ZERO_POINT);
        activation_uint8_sum += int8_activation_uint8[input_index];
    }
#ifdef E028_PROFILE
    { uint32_t elapsed = profile_elapsed_since_last_mark(); profile_current[PROFILE_REQUANTIZATION] += elapsed; profile_add_linear_component(matrix_index, elapsed); }
#endif
    for (unsigned int output_index = 0; output_index < output_features; output_index++) {
        unsigned int chunk_within_matrix = output_index / rows_per_chunk;
        unsigned int row_within_chunk = output_index % rows_per_chunk;
        unsigned int rows_in_chunk = output_features - chunk_within_matrix * rows_per_chunk;
        if (rows_in_chunk > rows_per_chunk) {
            rows_in_chunk = rows_per_chunk;
        }
        const volatile uint8_t *chunk = int8_chunk_payloads[first_chunk_index + chunk_within_matrix];
        const volatile uint8_t *scale_bytes = chunk + INT8_CHUNK_MAGIC_BYTES + rows_in_chunk * input_features;
        const volatile uint8_t *sum_bytes = scale_bytes + 4 * rows_in_chunk;
        unsigned long long unsigned_product_total = 0;
#ifdef E028_PROFILE
        profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
        for (unsigned int chunk_index = 0; chunk_index < input_features / DOT_CHUNK_INPUTS; chunk_index++) {
            mlt_row_pointer = (const uint8_t *)(chunk + INT8_CHUNK_MAGIC_BYTES) + row_within_chunk * input_features +
                              chunk_index * DOT_CHUNK_INPUTS;
            mlt_activation_pointer = int8_activation_uint8 + chunk_index * DOT_CHUNK_INPUTS;
            mlt_element_count = DOT_CHUNK_INPUTS;
            unsigned_product_total += dot_row_mlt_sum();
        }
#ifdef E028_PROFILE
        { uint32_t elapsed = profile_elapsed_since_last_mark(); profile_current[PROFILE_INT8_DOT] += elapsed; profile_add_linear_component(matrix_index, elapsed); }
#endif
#ifdef E028_PROFILE
        profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
        long long row_code_sum = read_int32_little_endian(sum_bytes + 4 * row_within_chunk);
        long long accumulator = (long long)unsigned_product_total -
                                (long long)INT8_ZERO_POINT * ((long long)activation_uint8_sum + row_code_sum);
        long long row_scale_q24 = read_uint32_little_endian_from_volatile(scale_bytes + 4 * row_within_chunk);
        long long output_value = (accumulator * row_scale_q24 * activation_scale_q16 +
                                  (1LL << (INT8_ROW_SCALE_FRACTION_BITS - 1))) >> INT8_ROW_SCALE_FRACTION_BITS;
        output_q16[output_index] = checked_int32(output_value);
#ifdef E028_PROFILE
        { uint32_t elapsed = profile_elapsed_since_last_mark(); profile_current[PROFILE_REQUANTIZATION] += elapsed; profile_add_linear_component(matrix_index, elapsed); }
#endif
    }
}

static void run_ternary_linear_q16(const int32_t *input_q16, unsigned int input_features, unsigned int matrix_index,
                                   unsigned int output_features, int32_t *output_q16) {
    if (mix_matrix_rows_per_int8_chunk[matrix_index] != 0) {
        run_int8_row_scale_linear_q16(input_q16, input_features, matrix_index, output_features, output_q16);
        return;
    }
    const volatile uint8_t *packed_weight_bytes = matrix_payloads[matrix_index] + PACKED_WEIGHTS_OFFSET_BYTES;
    const volatile uint8_t *scale_bytes = matrix_payloads[matrix_index] + stage2_matrix_scale_offset_bytes[matrix_index];
    unsigned int groups_per_row = input_features / LUT_GROUP_INPUTS;
    unsigned int scale_blocks_per_row = input_features / SCALE_BLOCK_INPUTS;
#ifdef E028_PROFILE
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
    long long activation_scale_q16 = quantize_q16_to_int8_codes(input_q16, input_features, lut_input_int8);
#ifdef E028_PROFILE
    { uint32_t elapsed = profile_elapsed_since_last_mark(); profile_current[PROFILE_REQUANTIZATION] += elapsed; profile_add_linear_component(matrix_index, elapsed); }
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
    build_subset_sum_tables(groups_per_row);
    for (unsigned int output_index = 0; output_index < output_features; output_index++) {
        long long accumulator = 0;
        for (unsigned int scale_block = 0; scale_block < scale_blocks_per_row; scale_block++) {
            long long block_sum = 0;
            for (unsigned int group_in_block = 0; group_in_block < GROUPS_PER_SCALE_BLOCK; group_in_block++) {
                unsigned int group = scale_block * GROUPS_PER_SCALE_BLOCK + group_in_block;
                uint8_t masks = plus_and_minus_masks_by_packed_byte[packed_weight_bytes[output_index * groups_per_row + group]];
                if (masks == INVALID_PACKED_BYTE_MARKER) {
                    eclipse_fatal_error("invalid 2-bit ternary slot 0b11", output_index * groups_per_row + group);
                }
                block_sum += subset_sum_tables[group][masks & 0x0Fu] - subset_sum_tables[group][masks >> 4];
            }
            long long scale_q88 = read_uint16_little_endian(scale_bytes + 2 * (output_index * scale_blocks_per_row + scale_block));
            accumulator += block_sum * scale_q88;
        }
        output_q16[output_index] = checked_int32((accumulator * activation_scale_q16 + 128) >> 8);
    }
#ifdef E028_PROFILE
    { uint32_t elapsed = profile_elapsed_since_last_mark(); profile_current[PROFILE_TERNARY_KERNEL] += elapsed; profile_add_linear_component(matrix_index, elapsed); }
#endif
}

/* DUPLICATE_OF: calc/infer_stage2_ops/src/main.c:rmsnorm_q16 (same arithmetic; weight vector taken by index). */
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

static void rmsnorm_q16(const int32_t *input_q16, unsigned int norm_index, int32_t *output_q16) {
    const volatile uint8_t *weight_bytes = norm_payload + 4 + norm_index * NORM_VECTOR_BYTES;
    long long sum_of_squares = 0;
    for (unsigned int index = 0; index < STAGE2_DIM; index++) {
        sum_of_squares += (long long)input_q16[index] * (long long)input_q16[index];
    }
    long long mean_square_q32 = sum_of_squares / STAGE2_DIM + RMSNORM_EPSILON_Q32;
    long long root_mean_square_q16 = (long long)integer_square_root_floor((unsigned long long)mean_square_q32);
    if (root_mean_square_q16 < 1) {
        root_mean_square_q16 = 1;
    }
    long long inverse_q16 = (1LL << 32) / root_mean_square_q16;
    for (unsigned int index = 0; index < STAGE2_DIM; index++) {
        long long normalized_q16 = ((long long)input_q16[index] * inverse_q16) >> 16;
        long long weight_q12 = read_int16_little_endian(weight_bytes + 2 * index);
        output_q16[index] = checked_int32((normalized_q16 * weight_q12) >> RMSNORM_WEIGHT_FRACTIONAL_BITS);
    }
}

/* Rotates (even, odd) pairs in place; pair index mod 16 selects the rope row entry (reference: rotate_pairs_q16). */
static void rotate_pairs_q16_in_place(int32_t *vector_q16, unsigned int length, const int32_t *cos_row_q16,
                                      const int32_t *sin_row_q16) {
    for (unsigned int pair = 0; pair < length / 2; pair++) {
        unsigned int pair_head_index = pair % ROPE_PAIRS_PER_HEAD;
        long long cos_value = cos_row_q16[pair_head_index];
        long long sin_value = sin_row_q16[pair_head_index];
        long long even = vector_q16[2 * pair];
        long long odd = vector_q16[2 * pair + 1];
        vector_q16[2 * pair] = checked_int32((even * cos_value - odd * sin_value + SIXTEEN_BIT_ROUNDING) >> 16);
        vector_q16[2 * pair + 1] = checked_int32((even * sin_value + odd * cos_value + SIXTEEN_BIT_ROUNDING) >> 16);
    }
}

/* Returns the int32 Q16 step (ceil(max |v| / 127), at least 1) and writes int8 codes (round half away from zero). */
static int32_t quantize_kv_vector_q16_to_int8(const int32_t *vector_q16, unsigned int length, int8_t *codes_out) {
    unsigned long long maximum_absolute = 0;
    for (unsigned int index = 0; index < length; index++) {
        long long value = vector_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        if (absolute > maximum_absolute) {
            maximum_absolute = absolute;
        }
    }
    unsigned long long step_q16 = (maximum_absolute + INT8_CODE_MAXIMUM - 1) / INT8_CODE_MAXIMUM;
    if (step_q16 < 1) {
        step_q16 = 1;
    }
    if (step_q16 > 2147483647ULL) {
        eclipse_fatal_error("KV step exceeds int32", (uint32_t)step_q16);
    }
    for (unsigned int index = 0; index < length; index++) {
        long long value = vector_q16[index];
        unsigned long long absolute = value < 0 ? (unsigned long long)(-value) : (unsigned long long)value;
        long long magnitude = (long long)((absolute * 2ULL + step_q16) / (2ULL * step_q16));
        if (magnitude > INT8_CODE_MAXIMUM) {
            eclipse_fatal_error("KV code exceeds 127", (uint32_t)magnitude);
        }
        codes_out[index] = (int8_t)(value < 0 ? -magnitude : magnitude);
    }
    return (int32_t)step_q16;
}

/* DUPLICATE_OF: calc/infer_stage2_ops/src/main.c:softmax_q16 (length as argument, int64 scores, Q16 weights out). */
static void softmax_q16_of_length(const long long *scores_q16, unsigned int length, long long *weights_q16) {
    long long maximum = scores_q16[0];
    for (unsigned int index = 1; index < length; index++) {
        if (scores_q16[index] > maximum) {
            maximum = scores_q16[index];
        }
    }
    long long total = 0;
    for (unsigned int index = 0; index < length; index++) {
        long long negative_delta = maximum - scores_q16[index];
        long long table_index_float = (negative_delta * (EXPONENT_TABLE_SIZE - 1) + 524288LL) / 1048576LL;
        if (table_index_float >= EXPONENT_TABLE_SIZE) {
            softmax_exponentials[index] = 0;
        } else {
            long long reversed_index = (EXPONENT_TABLE_SIZE - 1) - table_index_float;
            softmax_exponentials[index] =
                read_int32_little_endian(table_payload + STAGE2_EXPONENT_TABLE_OFFSET_BYTES + 4 * reversed_index);
        }
        total += softmax_exponentials[index];
    }
    if (total <= 0) {
        eclipse_fatal_error("softmax total is not positive", (uint32_t)total);
    }
    for (unsigned int index = 0; index < length; index++) {
        weights_q16[index] = (softmax_exponentials[index] << 16) / total;
    }
}

/* DUPLICATE_OF: calc/infer_stage2_ops/src/main.c:swiglu_hidden_q16 (length 640, table from ECST). */
static void swiglu_hidden_q16(const int32_t *gate_input_q16, const int32_t *up_input_q16, int32_t *hidden_output_q16) {
    for (unsigned int index = 0; index < STAGE2_HIDDEN_DIM; index++) {
        long long shifted_numerator =
            ((long long)gate_input_q16[index] + SIGMOID_HALF_RANGE_Q16) * (SIGMOID_TABLE_SIZE - 1) + SIGMOID_HALF_RANGE_Q16;
        long long table_index = shifted_numerator < 0 ? 0 : shifted_numerator / (2 * SIGMOID_HALF_RANGE_Q16);
        if (table_index > SIGMOID_TABLE_SIZE - 1) {
            table_index = SIGMOID_TABLE_SIZE - 1;
        }
        long long sigmoid_q16 = read_int32_little_endian(table_payload + STAGE2_SIGMOID_TABLE_OFFSET_BYTES + 4 * table_index);
        long long silu_value_q16 = ((long long)gate_input_q16[index] * sigmoid_q16) >> 16;
        hidden_output_q16[index] = checked_int32((silu_value_q16 * up_input_q16[index]) >> 16);
    }
}

/* Attention for one layer and one position over positions 0..position (reference: _attend). */
static void attend_q16(unsigned int layer, unsigned int position, const int32_t *query_all_heads_q16, int32_t *attended_out_q16) {
    for (unsigned int head = 0; head < STAGE2_N_HEADS; head++) {
        unsigned int kv_base = (head / KV_MULTIPLIER) * HEAD_SIZE;
        unsigned int query_base = head * HEAD_SIZE;
        for (unsigned int earlier = 0; earlier <= position; earlier++) {
            long long dot_codes_times_query = 0;
            for (unsigned int dimension = 0; dimension < HEAD_SIZE; dimension++) {
                dot_codes_times_query += (long long)key_codes[layer][earlier][kv_base + dimension] *
                                         (long long)query_all_heads_q16[query_base + dimension];
            }
            long long dots_q32 = dot_codes_times_query * key_steps_q16[layer][earlier];
            if (dots_q32 > ATTENTION_DOT_BOUND || dots_q32 < -ATTENTION_DOT_BOUND) {
                eclipse_fatal_error("attention dot product exceeds 2^46", layer);
            }
            attention_scores_q16[earlier] = (dots_q32 * RECIPROCAL_SQRT_HEAD_SIZE_Q16 + THIRTY_TWO_BIT_ROUNDING) >> 32;
        }
        softmax_q16_of_length(attention_scores_q16, position + 1, attention_weights_q16);
        for (unsigned int earlier = 0; earlier <= position; earlier++) {
            attention_coefficients_q32[earlier] = attention_weights_q16[earlier] * value_steps_q16[layer][earlier];
        }
        for (unsigned int dimension = 0; dimension < HEAD_SIZE; dimension++) {
            long long attended_q32 = 0;
            for (unsigned int earlier = 0; earlier <= position; earlier++) {
                attended_q32 += (long long)value_codes[layer][earlier][kv_base + dimension] * attention_coefficients_q32[earlier];
            }
            attended_out_q16[query_base + dimension] = checked_int32((attended_q32 + SIXTEEN_BIT_ROUNDING) >> 16);
        }
    }
}

static void add_residual_checked(int32_t *residual, const int32_t *projection, unsigned int length) {
    for (unsigned int index = 0; index < length; index++) {
        residual[index] = checked_int32((long long)residual[index] + projection[index]);
    }
}

/* Forward pass for one token at one position; writes the position's KV entries and the 1024 Q16 logits. */
static void forward_one_position(unsigned int token, unsigned int position) {
    if (token >= STAGE2_VOCAB_SIZE) {
        eclipse_fatal_error("token outside the vocabulary", token);
    }
    if (position >= MAXIMUM_POSITIONS) {
        eclipse_fatal_error("position outside the KV cache", position);
    }
    unsigned int embedding_chunk = token / STAGE2_EMBEDDING_ROWS_PER_APPVAR;
    unsigned int embedding_row = token % STAGE2_EMBEDDING_ROWS_PER_APPVAR;
    const volatile uint8_t *chunk_bytes = embedding_payloads[embedding_chunk];
    long long embedding_row_scale_q16 =
        read_int32_little_endian(chunk_bytes + STAGE2_EMBEDDING_SCALES_OFFSET_BYTES + 4 * embedding_row);
#ifdef E028_PROFILE
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
    for (unsigned int index = 0; index < STAGE2_DIM; index++) {
        int8_t code = (int8_t)chunk_bytes[STAGE2_EMBEDDING_CODES_OFFSET_BYTES + embedding_row * EMBEDDING_CODE_BYTES_PER_ROW + index];
        residual_q16[index] = checked_int32((long long)code * embedding_row_scale_q16);
    }
#ifdef E028_PROFILE
    profile_current[PROFILE_EMBEDDING] += profile_elapsed_since_last_mark();
#endif

    int32_t cos_row_q16[ROPE_PAIRS_PER_HEAD];
    int32_t sin_row_q16[ROPE_PAIRS_PER_HEAD];
    for (unsigned int pair = 0; pair < ROPE_PAIRS_PER_HEAD; pair++) {
        cos_row_q16[pair] = read_int32_little_endian(rope_payload + STAGE2_ROPE_COS_OFFSET_BYTES + 4 * (position * ROPE_PAIRS_PER_HEAD + pair));
        sin_row_q16[pair] = read_int32_little_endian(rope_payload + STAGE2_ROPE_SIN_OFFSET_BYTES + 4 * (position * ROPE_PAIRS_PER_HEAD + pair));
    }

    for (unsigned int layer = 0; layer < STAGE2_N_LAYERS; layer++) {
        unsigned int matrix_base = LAYER_MATRIX_SLOTS * layer;
        PROFILED_CALL(PROFILE_RMSNORM, rmsnorm_q16(residual_q16, 2 * layer, normed_q16));
        run_ternary_linear_q16(normed_q16, STAGE2_DIM, matrix_base + SLOT_WQ, STAGE2_DIM, query_q16);
        run_ternary_linear_q16(normed_q16, STAGE2_DIM, matrix_base + SLOT_WK, KV_DIMENSION, key_q16);
        run_ternary_linear_q16(normed_q16, STAGE2_DIM, matrix_base + SLOT_WV, KV_DIMENSION, value_q16);
        rotate_pairs_q16_in_place(query_q16, STAGE2_DIM, cos_row_q16, sin_row_q16);
        rotate_pairs_q16_in_place(key_q16, KV_DIMENSION, cos_row_q16, sin_row_q16);
        key_steps_q16[layer][position] = quantize_kv_vector_q16_to_int8(key_q16, KV_DIMENSION, key_codes[layer][position]);
        value_steps_q16[layer][position] = quantize_kv_vector_q16_to_int8(value_q16, KV_DIMENSION, value_codes[layer][position]);
        PROFILED_CALL(PROFILE_ATTENTION, attend_q16(layer, position, query_q16, attended_q16));
        run_ternary_linear_q16(attended_q16, STAGE2_DIM, matrix_base + SLOT_WO, STAGE2_DIM, projection_q16);
        add_residual_checked(residual_q16, projection_q16, STAGE2_DIM);

        PROFILED_CALL(PROFILE_RMSNORM, rmsnorm_q16(residual_q16, 2 * layer + 1, normed_q16));
        run_ternary_linear_q16(normed_q16, STAGE2_DIM, matrix_base + SLOT_W1, STAGE2_HIDDEN_DIM, gate_q16);
        run_ternary_linear_q16(normed_q16, STAGE2_DIM, matrix_base + SLOT_W3, STAGE2_HIDDEN_DIM, up_q16);
        swiglu_hidden_q16(gate_q16, up_q16, hidden_q16);
        run_ternary_linear_q16(hidden_q16, STAGE2_HIDDEN_DIM, matrix_base + SLOT_W2, STAGE2_DIM, projection_q16);
        add_residual_checked(residual_q16, projection_q16, STAGE2_DIM);
    }

    PROFILED_CALL(PROFILE_RMSNORM, rmsnorm_q16(residual_q16, NORM_FINAL_INDEX, normed_q16));
#ifdef E028_PROFILE
    profile_last_timer_value = timer_GetSafe(2, TIMER_UP);
#endif
    long long final_activation_scale_q16 = quantize_q16_to_int8_codes(normed_q16, STAGE2_DIM, lut_input_int8);
    for (unsigned int output_token = 0; output_token < STAGE2_VOCAB_SIZE; output_token++) {
        const volatile uint8_t *row_chunk_bytes = embedding_payloads[output_token / STAGE2_EMBEDDING_ROWS_PER_APPVAR];
        unsigned int row = output_token % STAGE2_EMBEDDING_ROWS_PER_APPVAR;
        long long row_scale_q16 = read_int32_little_endian(row_chunk_bytes + STAGE2_EMBEDDING_SCALES_OFFSET_BYTES + 4 * row);
        long long accumulator = 0;
        for (unsigned int index = 0; index < STAGE2_DIM; index++) {
            int8_t code = (int8_t)row_chunk_bytes[STAGE2_EMBEDDING_CODES_OFFSET_BYTES + row * EMBEDDING_CODE_BYTES_PER_ROW + index];
            accumulator += (long long)code * lut_input_int8[index];
        }
        logits_q16[output_token] = checked_int32((accumulator * final_activation_scale_q16 * row_scale_q16 + SIXTEEN_BIT_ROUNDING) >> 16);
    }
#ifdef E028_PROFILE
    profile_current[PROFILE_OUTPUT_HEAD] += profile_elapsed_since_last_mark();
#endif
}

static uint32_t fnv1a_32_update_with_int32_little_endian(uint32_t hash_value, int32_t value) {
    for (unsigned int byte_index = 0; byte_index < 4; byte_index++) {
        hash_value ^= (uint8_t)((uint32_t)value >> (8 * byte_index));
        hash_value *= 0x01000193u;
    }
    return hash_value;
}

static void find_all_appvar_payloads(void) {
    for (unsigned int index = 0; index < STAGE2_MATRIX_APPVAR_COUNT; index++) {
        if (mix_matrix_rows_per_int8_chunk[index] != 0) {
            continue; /* INT8 matrix: its chunks are loaded below, its ternary AppVar is not in the archive */
        }
        if (!find_archived_appvar_payload(stage2_matrix_appvar_names[index], &matrix_payloads[index])) {
            eclipse_fatal_error("S2MIX matrix appvar not found", index);
        }
    }
    for (unsigned int chunk_index = 0; chunk_index < MIX_INT8_CHUNK_COUNT; chunk_index++) {
        if (!find_archived_appvar_payload(mix_int8_chunk_appvar_names[chunk_index], &int8_chunk_payloads[chunk_index])) {
            eclipse_fatal_error("S2MIX int8 chunk appvar not found", chunk_index);
        }
    }
    for (unsigned int index = 0; index < STAGE2_EMBEDDING_APPVAR_COUNT; index++) {
        if (!find_archived_appvar_payload(stage2_embedding_appvar_names[index], &embedding_payloads[index])) {
            eclipse_fatal_error("S2MIX embedding appvar not found", index);
        }
    }
    if (!find_archived_appvar_payload("ECSN", &norm_payload) || !find_archived_appvar_payload("ECSR", &rope_payload) ||
        !find_archived_appvar_payload("ECST", &table_payload)) {
        eclipse_fatal_error("S2MIX norm, rope or table appvar not found", 0);
    }
}

/* Greedy generation: step s runs position s with the token chosen at step s - 1 (BOS at step 0). S2GOLD (raw bytes,
   written by calc/infer_stage2_forward/make_stage2_generation_appvars.py): int32 LE logits hash per step, then int32 LE
   token per step. The program counts mismatches against it; the host reads the counts from the result block.
   Timing is not measured in the program: Timer 2 wraps long before a 32-token run ends, so E021 uses the runner's
   emulated clock (emulated_milliseconds_at_launch and _at_finish). */
#ifndef GENERATION_STEPS
#define GENERATION_STEPS 32
#endif
#define GOLDEN_APPVAR_NAME "S2GOLD"
#define GOLDEN_TOKENS_OFFSET_BYTES (4 * GENERATION_STEPS)

static unsigned int index_of_first_maximum_logit(void) {
    unsigned int argmax_token = 0;
    for (unsigned int token = 1; token < STAGE2_VOCAB_SIZE; token++) {
        if (logits_q16[token] > logits_q16[argmax_token]) {
            argmax_token = token;
        }
    }
    return argmax_token;
}

static uint32_t hash_logits_q16(void) {
    uint32_t logits_hash = 0x811C9DC5u;
    for (unsigned int token = 0; token < STAGE2_VOCAB_SIZE; token++) {
        logits_hash = fnv1a_32_update_with_int32_little_endian(logits_hash, logits_q16[token]);
    }
    return logits_hash;
}

int main(void) {
    eclipse_result_block_begin();
    find_all_appvar_payloads();
    const volatile uint8_t *golden_bytes;
    if (!find_archived_appvar_payload(GOLDEN_APPVAR_NAME, &golden_bytes)) {
        eclipse_fatal_error("S2GOLD appvar not found", 0);
    }
    build_plus_and_minus_mask_table();

    unsigned int hash_mismatches = 0;
    unsigned int token_mismatches = 0;
    unsigned int first_mismatch_step = GENERATION_STEPS;
#ifndef E028_PROFILE
    unsigned int token_for_this_step = BEGINNING_OF_SEQUENCE_TOKEN_ID;
#endif
    unsigned int generated_token_at_step = 0;
    uint32_t logits_hash_at_step = 0; /* uint32_t: unsigned int is 24-bit on eZ80 (ADL) */

#ifdef E028_PROFILE
    forward_one_position(BEGINNING_OF_SEQUENCE_TOKEN_ID, 0); /* warm-up: archive and code paths are active */
    for (unsigned int repetition = 0; repetition < PROFILE_REPETITIONS; repetition++) {
        for (unsigned int category = 0; category < PROFILE_CATEGORY_COUNT; category++) profile_current[category] = 0;
        profile_start_timer();
        forward_one_position(BEGINNING_OF_SEQUENCE_TOKEN_ID, 0);
        profile_current[PROFILE_TOTAL] = timer_GetSafe(2, TIMER_UP);
        for (unsigned int category = 0; category < PROFILE_CATEGORY_COUNT; category++) {
            profile_samples[category][repetition] = profile_current[category];
        }
    }
    logits_hash_at_step = hash_logits_q16();
    generated_token_at_step = index_of_first_maximum_logit();
    hash_mismatches = logits_hash_at_step != (uint32_t)read_int32_little_endian(golden_bytes) ? 1 : 0;
    token_mismatches = generated_token_at_step != (unsigned int)read_int32_little_endian(golden_bytes + GOLDEN_TOKENS_OFFSET_BYTES) ? 1 : 0;
    first_mismatch_step = (hash_mismatches || token_mismatches) ? 0 : PROFILE_REPETITIONS;
#else
    for (unsigned int step = 0; step < GENERATION_STEPS; step++) {
        forward_one_position(token_for_this_step, step);
        logits_hash_at_step = hash_logits_q16();
        generated_token_at_step = index_of_first_maximum_logit();
        uint32_t expected_hash = read_int32_little_endian(golden_bytes + 4 * step);
        uint32_t expected_token = read_int32_little_endian(golden_bytes + GOLDEN_TOKENS_OFFSET_BYTES + 4 * step);
        bool step_mismatches = logits_hash_at_step != expected_hash || generated_token_at_step != expected_token;
        if (logits_hash_at_step != expected_hash) {
            hash_mismatches++;
        }
        if (generated_token_at_step != expected_token) {
            token_mismatches++;
        }
        if (step_mismatches && first_mismatch_step == GENERATION_STEPS) {
            first_mismatch_step = step;
        }
        token_for_this_step = generated_token_at_step;
    }
#endif

    eclipse_result_block_record("gen_steps", GENERATION_STEPS);
    eclipse_result_block_record("hash_mism", hash_mismatches);
    eclipse_result_block_record("token_mism", token_mismatches);
    eclipse_result_block_record("first_mism_step", first_mismatch_step);
    eclipse_result_block_record("last_token", generated_token_at_step);
    eclipse_result_block_record("last_logit_fnv", logits_hash_at_step);
#ifdef E028_PROFILE
    static const char *const profile_names[PROFILE_CATEGORY_COUNT] = {
        "emb", "rms", "req", "i8dot", "t3kern", "attn", "mlp", "proj", "head", "total"};
    uint32_t sorted_samples[PROFILE_REPETITIONS];
    for (unsigned int category = 0; category < PROFILE_CATEGORY_COUNT; category++) {
        for (unsigned int index = 0; index < PROFILE_REPETITIONS; index++) sorted_samples[index] = profile_samples[category][index];
        for (unsigned int left = 0; left < PROFILE_REPETITIONS; left++) {
            for (unsigned int right = left + 1; right < PROFILE_REPETITIONS; right++) {
                if (sorted_samples[right] < sorted_samples[left]) {
                    uint32_t swap_value = sorted_samples[left];
                    sorted_samples[left] = sorted_samples[right];
                    sorted_samples[right] = swap_value;
                }
            }
        }
        char metric_name[16];
        strcpy(metric_name, profile_names[category]);
        strcat(metric_name, "_med");
        eclipse_result_block_record(metric_name, sorted_samples[PROFILE_REPETITIONS / 2]);
        strcpy(metric_name, profile_names[category]);
        strcat(metric_name, "_min");
        eclipse_result_block_record(metric_name, sorted_samples[0]);
        strcpy(metric_name, profile_names[category]);
        strcat(metric_name, "_max");
        eclipse_result_block_record(metric_name, sorted_samples[PROFILE_REPETITIONS - 1]);
        strcpy(metric_name, profile_names[category]);
        strcat(metric_name, "_iqr");
        uint32_t lower_quartile_twice = sorted_samples[7] + sorted_samples[8];
        uint32_t upper_quartile_twice = sorted_samples[22] + sorted_samples[23];
        eclipse_result_block_record(metric_name, (upper_quartile_twice - lower_quartile_twice) / 2);
    }
#endif
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
