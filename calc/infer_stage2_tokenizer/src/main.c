/* calc/infer_stage2_tokenizer/src/main.c
   P5-T02.2: program S2TOK encodes the 20 golden prompts (AppVar ECTKG) with the integer BPE encoder and compares
   every token ID with the SentencePiece oracle. The piece table (AppVar ECTKN) is read in place from archive flash.

   Same rules as reference/stage2_bpe_integer_reference.py (the host oracle for this program):
     escape: prepend U+2581 (bytes E2 96 81), each space becomes U+2581; each character is one symbol;
     merge: among adjacent symbols whose concatenated bytes are a piece, take the highest score, leftmost on a tie;
     stop when no pair merges; control IDs 0 to 2 never match.
   A symbol is a span of the escaped buffer; the two symbols of a pair are adjacent, so their merged bytes are contiguous.

   Results (result block): prompt_count, mismatch_count, first_mism_idx (prompt_count when none), tokens_total,
   token_fnv1a32 (FNV-1a 32 over all encoded token IDs as uint16 little endian; compared with the host manifest). */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define PIECE_TABLE_APPVAR_NAME "ECTKN"
#define GOLDEN_APPVAR_NAME "ECTKG"
#define EXPECTED_VOCABULARY_SIZE 1024
#define EXPECTED_PIECE_RECORD_BYTES 27
#define PIECE_BYTES_MAXIMUM 24
#define PIECE_TABLE_HEADER_BYTES 4
#define CONTROL_PIECE_COUNT 3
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

static const volatile uint8_t *piece_table_bytes;
static const volatile uint8_t *golden_bytes;

static uint8_t escaped_text_bytes[ESCAPED_TEXT_MAXIMUM_BYTES];
static uint16_t escaped_text_length;
static uint16_t symbol_start_offset[SYMBOLS_MAXIMUM];
static uint16_t symbol_length_bytes[SYMBOLS_MAXIMUM];
static uint16_t symbol_count;
static uint16_t encoded_token_ids[SYMBOLS_MAXIMUM]; /* token IDs go up to 1023: uint16_t, not uint8_t */

static const volatile uint8_t *piece_record_for_token(uint16_t token_id) {
    return piece_table_bytes + PIECE_TABLE_HEADER_BYTES + (uint32_t)token_id * EXPECTED_PIECE_RECORD_BYTES;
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

/* Returns the token ID whose piece equals the given bytes, or -1 when no piece matches. Control IDs never match. */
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

static void escape_prompt_into_symbols(const uint8_t *prompt_bytes, uint8_t prompt_length) {
    static const uint8_t sentencepiece_space_symbol[3] = {0xE2, 0x96, 0x81};
    escaped_text_length = 0;
    symbol_count = 0;
    /* add_dummy_prefix: one U+2581 before the text */
    memcpy(escaped_text_bytes, sentencepiece_space_symbol, SPACE_SYMBOL_BYTES_LENGTH);
    symbol_start_offset[symbol_count] = 0;
    symbol_length_bytes[symbol_count] = SPACE_SYMBOL_BYTES_LENGTH;
    symbol_count++;
    escaped_text_length = SPACE_SYMBOL_BYTES_LENGTH;
    for (uint8_t byte_index = 0; byte_index < prompt_length; byte_index++) {
        uint8_t prompt_byte = prompt_bytes[byte_index];
        if (prompt_byte >= 0x80) {
            eclipse_fatal_error("golden prompt byte is not ASCII", prompt_byte);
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
    }
}

static void check_every_symbol_has_a_single_character_piece(void) {
    for (uint16_t symbol_index = 0; symbol_index < symbol_count; symbol_index++) {
        if (find_token_id_for_piece_bytes(escaped_text_bytes + symbol_start_offset[symbol_index],
                                          (uint8_t)symbol_length_bytes[symbol_index]) < 0) {
            eclipse_fatal_error("character has no single-character piece", escaped_text_bytes[symbol_start_offset[symbol_index]]);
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
            /* strictly greater keeps the leftmost pair on a tie, because positions are scanned left to right */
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

/* Encodes one prompt into encoded_token_ids and returns the number of tokens. */
static uint8_t encode_prompt_into_token_ids(const uint8_t *prompt_bytes, uint8_t prompt_length) {
    escape_prompt_into_symbols(prompt_bytes, prompt_length);
    check_every_symbol_has_a_single_character_piece();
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

static uint16_t read_uint16_little_endian(const volatile uint8_t *bytes) {
    return (uint16_t)(bytes[0] | (bytes[1] << 8));
}

static void fnv1a_32_add_byte(uint32_t *hash, uint8_t byte_value) {
    *hash ^= byte_value;
    *hash *= FNV1A_32_PRIME;
}

int main(void) {
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload(PIECE_TABLE_APPVAR_NAME, &piece_table_bytes)) {
        eclipse_fatal_error("ECTKN appvar not found", 0);
    }
    if (!find_archived_appvar_payload(GOLDEN_APPVAR_NAME, &golden_bytes)) {
        eclipse_fatal_error("ECTKG appvar not found", 0);
    }
    if (read_uint16_little_endian(piece_table_bytes) != EXPECTED_VOCABULARY_SIZE ||
        read_uint16_little_endian(piece_table_bytes + 2) != EXPECTED_PIECE_RECORD_BYTES) {
        eclipse_fatal_error("ECTKN header differs from the host layout", read_uint16_little_endian(piece_table_bytes));
    }
    if (read_uint16_little_endian(golden_bytes) != EXPECTED_PROMPT_COUNT ||
        read_uint16_little_endian(golden_bytes + 2) != EXPECTED_GOLDEN_RECORD_BYTES) {
        eclipse_fatal_error("ECTKG header differs from the host layout", read_uint16_little_endian(golden_bytes));
    }

    uint32_t mismatch_count = 0;
    uint32_t first_mismatch_index = EXPECTED_PROMPT_COUNT;
    uint32_t tokens_total = 0;
    uint32_t token_fnv1a32 = FNV1A_32_OFFSET_BASIS;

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
        for (uint8_t token_index = 0; token_index < computed_token_count; token_index++) {
            fnv1a_32_add_byte(&token_fnv1a32, (uint8_t)(encoded_token_ids[token_index] & 0xFF));
            fnv1a_32_add_byte(&token_fnv1a32, (uint8_t)(encoded_token_ids[token_index] >> 8));
        }
        tokens_total += computed_token_count;
    }

    eclipse_result_block_record("prompt_count", EXPECTED_PROMPT_COUNT);
    eclipse_result_block_record("mismatch_count", mismatch_count);
    eclipse_result_block_record("first_mism_idx", first_mismatch_index);
    eclipse_result_block_record("tokens_total", tokens_total);
    eclipse_result_block_record("token_fnv1a32", token_fnv1a32);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
