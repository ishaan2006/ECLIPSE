/* S3-T07 / S3TOK: Stage 3 tok_v1 integer BPE encoder + decoder (OpenEvolve seed).
 *
 * Benchmarks encoding + decoding all 20 golden prompts (AppVar S3TKG) with piece table S3TKN.
 * Acceptance: mismatch_count == 0, decode_mism == 0, token_fnv1a32 and decode_fnv1a32 match seed.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define PIECE_TABLE_APPVAR_NAME "S3TKN"
#define GOLDEN_APPVAR_NAME "S3TKG"
#define EXPECTED_VOCABULARY_SIZE 1024
#define EXPECTED_PIECE_RECORD_BYTES 27
#define PIECE_BYTES_MAXIMUM 24
#define PIECE_TABLE_HEADER_BYTES 4
#define CONTROL_PIECE_COUNT 3
#define SPECIAL_TOKEN_START_ID 3
#define SPECIAL_TOKEN_END_ID 9
#define EXPECTED_GOLDEN_RECORD_BYTES 194
#define EXPECTED_PROMPT_COUNT 20
#define GOLDEN_HEADER_BYTES 4
#define GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES 64
#define GOLDEN_TOKENS_MAXIMUM 64
#define ESCAPED_TEXT_MAXIMUM_BYTES (3 + 3 * GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES)
#define SYMBOLS_MAXIMUM (1 + GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES)
#define SPACE_SYMBOL_BYTES_LENGTH 3
#define ASCII_SPACE 0x20
#define FNV1A_32_OFFSET_BASIS 2166136261UL
#define FNV1A_32_PRIME 16777619UL
#define BENCH_REPS 1

static const volatile uint8_t *piece_table_bytes;
static const volatile uint8_t *golden_bytes;

static uint8_t escaped_text_bytes[ESCAPED_TEXT_MAXIMUM_BYTES];
static uint16_t escaped_text_length;
static uint16_t symbol_start_offset[SYMBOLS_MAXIMUM];
static uint16_t symbol_length_bytes[SYMBOLS_MAXIMUM];
static uint16_t symbol_count;
static uint16_t encoded_token_ids[SYMBOLS_MAXIMUM];
static uint8_t decoded_prompt_bytes[GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES + 8];
static uint32_t bench_samples[BENCH_REPS];

static uint16_t read_uint16_little_endian(const volatile uint8_t *bytes) {
    return (uint16_t)(bytes[0] | (bytes[1] << 8));
}

// EVOLVE-BLOCK-START
static const volatile uint8_t *piece_record_for_token(uint16_t token_id) {
    return piece_table_bytes + PIECE_TABLE_HEADER_BYTES + (uint32_t)token_id * EXPECTED_PIECE_RECORD_BYTES;
}

/* Optional one-time setup from piece_table_bytes (S3TKN) only; must NOT read S3TKG. */
static void setup_tokenizer(void) {
}

static int32_t piece_score_for_token(uint16_t token_id) {
    const volatile uint8_t *record = piece_record_for_token(token_id);
    uint16_t score_bits = (uint16_t)(record[1 + PIECE_BYTES_MAXIMUM] | (record[2 + PIECE_BYTES_MAXIMUM] << 8));
    int32_t score = (int32_t)score_bits;
    if (score >= 32768) {
        score -= 65536;
    }
    return score;
}

static int32_t find_token_id_for_piece_bytes(const uint8_t *piece_bytes, uint8_t piece_length) {
    for (uint16_t token_id = CONTROL_PIECE_COUNT; token_id < EXPECTED_VOCABULARY_SIZE; token_id++) {
        const volatile uint8_t *record = piece_record_for_token(token_id);
        if (record[0] != piece_length) {
            continue;
        }
        bool is_equal = true;
        for (uint8_t byte_index = 0; byte_index < piece_length; byte_index++) {
            if (record[1 + byte_index] != piece_bytes[byte_index]) {
                is_equal = false;
                break;
            }
        }
        if (is_equal) {
            return (int32_t)token_id;
        }
    }
    return -1;
}

static uint8_t match_special_token_at_offset(const uint8_t *prompt_bytes, uint8_t prompt_length, uint8_t offset) {
    uint8_t best_length = 0;
    for (uint16_t token_id = SPECIAL_TOKEN_START_ID; token_id <= SPECIAL_TOKEN_END_ID; token_id++) {
        const volatile uint8_t *record = piece_record_for_token(token_id);
        uint8_t piece_length = record[0];
        if (piece_length <= best_length || offset + piece_length > prompt_length) {
            continue;
        }
        bool matches = true;
        for (uint8_t i = 0; i < piece_length; i++) {
            if (prompt_bytes[offset + i] != record[1 + i]) {
                matches = false;
                break;
            }
        }
        if (matches) {
            best_length = piece_length;
        }
    }
    return best_length;
}

static void escape_prompt_into_symbols(const uint8_t *prompt_bytes, uint8_t prompt_length) {
    static const uint8_t sentencepiece_space_symbol[3] = {0xE2, 0x96, 0x81};
    escaped_text_length = 0;
    symbol_count = 0;
    memcpy(escaped_text_bytes, sentencepiece_space_symbol, SPACE_SYMBOL_BYTES_LENGTH);
    symbol_start_offset[symbol_count] = 0;
    symbol_length_bytes[symbol_count] = SPACE_SYMBOL_BYTES_LENGTH;
    symbol_count++;
    escaped_text_length = SPACE_SYMBOL_BYTES_LENGTH;
    uint8_t byte_index = 0;
    while (byte_index < prompt_length) {
        uint8_t prompt_byte = prompt_bytes[byte_index];
        if (prompt_byte >= 0x80) {
            eclipse_fatal_error("golden prompt byte is not ASCII", prompt_byte);
        }
        uint8_t special_length = match_special_token_at_offset(prompt_bytes, prompt_length, byte_index);
        if (special_length > 0) {
            memcpy(escaped_text_bytes + escaped_text_length, prompt_bytes + byte_index, special_length);
            symbol_start_offset[symbol_count] = escaped_text_length;
            symbol_length_bytes[symbol_count] = special_length;
            escaped_text_length += special_length;
            symbol_count++;
            byte_index = (uint8_t)(byte_index + special_length);
            continue;
        }
        if (prompt_byte == ASCII_SPACE) {
            memcpy(escaped_text_bytes + escaped_text_length, sentencepiece_space_symbol, SPACE_SYMBOL_BYTES_LENGTH);
            symbol_length_bytes[symbol_count] = SPACE_SYMBOL_BYTES_LENGTH;
            escaped_text_length += SPACE_SYMBOL_BYTES_LENGTH;
        } else {
            escaped_text_bytes[escaped_text_length] = prompt_byte;
            symbol_length_bytes[symbol_count] = 1;
            escaped_text_length += 1;
        }
        symbol_start_offset[symbol_count] = (uint16_t)(escaped_text_length - symbol_length_bytes[symbol_count]);
        symbol_count++;
        byte_index++;
    }
}

static void check_every_symbol_has_a_piece(void) {
    for (uint16_t symbol_index = 0; symbol_index < symbol_count; symbol_index++) {
        if (find_token_id_for_piece_bytes(escaped_text_bytes + symbol_start_offset[symbol_index],
                                          (uint8_t)symbol_length_bytes[symbol_index]) < 0) {
            eclipse_fatal_error("symbol has no piece", escaped_text_bytes[symbol_start_offset[symbol_index]]);
        }
    }
}

static void merge_symbol_pairs_until_no_piece_matches(void) {
    while (true) {
        int32_t best_pair_position = -1;
        int32_t best_pair_score = 0;
        for (uint16_t position = 0; position + 1 < symbol_count; position++) {
            uint8_t merged_length = (uint8_t)(symbol_length_bytes[position] + symbol_length_bytes[position + 1]);
            if (merged_length > PIECE_BYTES_MAXIMUM) {
                continue;
            }
            int32_t merged_token_id = find_token_id_for_piece_bytes(
                escaped_text_bytes + symbol_start_offset[position], merged_length);
            if (merged_token_id < 0) {
                continue;
            }
            int32_t merged_score = piece_score_for_token((uint16_t)merged_token_id);
            if (best_pair_position < 0 || merged_score > best_pair_score) {
                best_pair_position = position;
                best_pair_score = merged_score;
            }
        }
        if (best_pair_position < 0) {
            return;
        }
        uint16_t left = (uint16_t)best_pair_position;
        symbol_length_bytes[left] = (uint16_t)(symbol_length_bytes[left] + symbol_length_bytes[left + 1]);
        for (uint16_t index = left + 1; index + 1 < symbol_count; index++) {
            symbol_start_offset[index] = symbol_start_offset[index + 1];
            symbol_length_bytes[index] = symbol_length_bytes[index + 1];
        }
        symbol_count--;
    }
}

static uint8_t encode_prompt_into_token_ids(const uint8_t *prompt_bytes, uint8_t prompt_length) {
    escape_prompt_into_symbols(prompt_bytes, prompt_length);
    check_every_symbol_has_a_piece();
    merge_symbol_pairs_until_no_piece_matches();
    for (uint16_t symbol_index = 0; symbol_index < symbol_count; symbol_index++) {
        int32_t token_id = find_token_id_for_piece_bytes(escaped_text_bytes + symbol_start_offset[symbol_index],
                                                         (uint8_t)symbol_length_bytes[symbol_index]);
        if (token_id < 0) {
            eclipse_fatal_error("merged symbol has no piece", symbol_index);
        }
        encoded_token_ids[symbol_index] = (uint16_t)token_id;
    }
    return (uint8_t)symbol_count;
}

static uint8_t decode_token_ids_to_ascii(const uint16_t *token_ids, uint8_t token_count) {
    uint8_t raw_decoded[ESCAPED_TEXT_MAXIMUM_BYTES];
    uint16_t raw_length = 0;
    for (uint8_t i = 0; i < token_count; i++) {
        uint16_t token_id = token_ids[i];
        if (token_id < CONTROL_PIECE_COUNT) {
            continue;
        }
        const volatile uint8_t *record = piece_record_for_token(token_id);
        uint8_t piece_length = record[0];
        for (uint8_t b = 0; b < piece_length; b++) {
            raw_decoded[raw_length++] = record[1 + b];
        }
    }
    uint16_t read_index = 0;
    if (raw_length >= 3 && raw_decoded[0] == 0xE2 && raw_decoded[1] == 0x96 && raw_decoded[2] == 0x81) {
        read_index = 3;
    }
    uint8_t out_length = 0;
    while (read_index < raw_length) {
        if (read_index + 3 <= raw_length &&
            raw_decoded[read_index] == 0xE2 &&
            raw_decoded[read_index + 1] == 0x96 &&
            raw_decoded[read_index + 2] == 0x81) {
            decoded_prompt_bytes[out_length++] = ASCII_SPACE;
            read_index += 3;
        } else {
            decoded_prompt_bytes[out_length++] = raw_decoded[read_index++];
        }
    }
    return out_length;
}
// EVOLVE-BLOCK-END

static void fnv1a_32_add_byte(uint32_t *hash, uint8_t byte_value) {
    *hash ^= byte_value;
    *hash *= FNV1A_32_PRIME;
}

static void run_all_20_prompts(uint32_t *out_mismatch, uint32_t *out_decode_mism,
                               uint32_t *out_first_mism, uint32_t *out_tokens_total,
                               uint32_t *out_tok_hash, uint32_t *out_dec_hash) {
    uint32_t mismatch_count = 0;
    uint32_t decode_mismatch_count = 0;
    uint32_t first_mismatch_index = EXPECTED_PROMPT_COUNT;
    uint32_t tokens_total = 0;
    uint32_t token_fnv1a32 = FNV1A_32_OFFSET_BASIS;
    uint32_t decoded_fnv1a32 = FNV1A_32_OFFSET_BASIS;

    for (uint16_t prompt_index = 0; prompt_index < EXPECTED_PROMPT_COUNT; prompt_index++) {
        const volatile uint8_t *record = golden_bytes + GOLDEN_HEADER_BYTES + (uint32_t)prompt_index * EXPECTED_GOLDEN_RECORD_BYTES;
        uint8_t prompt_length = record[0];
        uint8_t oracle_token_count = record[1 + GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES];
        if (prompt_length > GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES || oracle_token_count > GOLDEN_TOKENS_MAXIMUM) {
            eclipse_fatal_error("golden prompt record out of range", prompt_index);
        }
        uint8_t prompt_text[GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES];
        for (uint8_t byte_index = 0; byte_index < prompt_length; byte_index++) {
            prompt_text[byte_index] = record[1 + byte_index];
        }
        uint8_t computed_token_count = encode_prompt_into_token_ids(prompt_text, prompt_length);

        bool prompt_mismatches = computed_token_count != oracle_token_count;
        for (uint8_t token_index = 0; token_index < oracle_token_count && !prompt_mismatches; token_index++) {
            uint16_t oracle_token_id = read_uint16_little_endian(record + 2 + GOLDEN_PROMPT_TEXT_MAXIMUM_BYTES + 2 * token_index);
            if (encoded_token_ids[token_index] != oracle_token_id) {
                prompt_mismatches = true;
            }
        }
        if (prompt_mismatches) {
            mismatch_count++;
            if (first_mismatch_index == EXPECTED_PROMPT_COUNT) {
                first_mismatch_index = prompt_index;
            }
        }
        uint8_t decoded_length = decode_token_ids_to_ascii(encoded_token_ids, computed_token_count);
        if (decoded_length != prompt_length || memcmp(decoded_prompt_bytes, prompt_text, prompt_length) != 0) {
            decode_mismatch_count++;
        }
        for (uint8_t b = 0; b < decoded_length; b++) {
            fnv1a_32_add_byte(&decoded_fnv1a32, decoded_prompt_bytes[b]);
        }
        for (uint8_t token_index = 0; token_index < computed_token_count; token_index++) {
            fnv1a_32_add_byte(&token_fnv1a32, (uint8_t)(encoded_token_ids[token_index] & 0xFF));
            fnv1a_32_add_byte(&token_fnv1a32, (uint8_t)(encoded_token_ids[token_index] >> 8));
        }
        tokens_total += computed_token_count;
    }
    *out_mismatch = mismatch_count;
    *out_decode_mism = decode_mismatch_count;
    *out_first_mism = first_mismatch_index;
    *out_tokens_total = tokens_total;
    *out_tok_hash = token_fnv1a32;
    *out_dec_hash = decoded_fnv1a32;
}

static void sort_samples(uint32_t *values) {
    for (unsigned int i = 1; i < BENCH_REPS; ++i) {
        uint32_t v = values[i];
        unsigned int j = i;
        while (j > 0 && values[j - 1] > v) {
            values[j] = values[j - 1];
            --j;
        }
        values[j] = v;
    }
}

int main(void) {
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload(PIECE_TABLE_APPVAR_NAME, &piece_table_bytes)) {
        eclipse_fatal_error("S3TKN appvar not found", 0);
    }
    if (!find_archived_appvar_payload(GOLDEN_APPVAR_NAME, &golden_bytes)) {
        eclipse_fatal_error("S3TKG appvar not found", 0);
    }
    if (read_uint16_little_endian(piece_table_bytes) != EXPECTED_VOCABULARY_SIZE ||
        read_uint16_little_endian(piece_table_bytes + 2) != EXPECTED_PIECE_RECORD_BYTES) {
        eclipse_fatal_error("S3TKN header mismatch", read_uint16_little_endian(piece_table_bytes));
    }
    if (read_uint16_little_endian(golden_bytes) != EXPECTED_PROMPT_COUNT ||
        read_uint16_little_endian(golden_bytes + 2) != EXPECTED_GOLDEN_RECORD_BYTES) {
        eclipse_fatal_error("S3TKG header mismatch", read_uint16_little_endian(golden_bytes));
    }

    setup_tokenizer();
    uint32_t mismatch_count = 0, decode_mismatch_count = 0, first_mismatch_index = 0;
    uint32_t tokens_total = 0, token_fnv1a32 = 0, decoded_fnv1a32 = 0;
    for (unsigned int rep = 0; rep < BENCH_REPS; ++rep) {
        start_32k_tick_timer_on_timer_2();
        run_all_20_prompts(&mismatch_count, &decode_mismatch_count, &first_mismatch_index,
                           &tokens_total, &token_fnv1a32, &decoded_fnv1a32);
        bench_samples[rep] = read_32k_tick_timer_on_timer_2();
    }
    sort_samples(bench_samples);

    eclipse_result_block_record("prompt_count", EXPECTED_PROMPT_COUNT);
    eclipse_result_block_record("mismatch_count", mismatch_count);
    eclipse_result_block_record("decode_mism", decode_mismatch_count);
    eclipse_result_block_record("first_mism_idx", first_mismatch_index);
    eclipse_result_block_record("tokens_total", tokens_total);
    eclipse_result_block_record("token_fnv1a32", token_fnv1a32);
    eclipse_result_block_record("decode_fnv1a32", decoded_fnv1a32);
    eclipse_result_block_record("tok_ticks", bench_samples[BENCH_REPS / 2]);
    eclipse_result_block_record("tok_min", bench_samples[0]);
    eclipse_result_block_record("tok_max", bench_samples[BENCH_REPS - 1]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
