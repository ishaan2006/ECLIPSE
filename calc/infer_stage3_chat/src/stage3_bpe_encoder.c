#include "stage3_bpe_encoder.h"
#include <string.h>

#define EXPECTED_VOCABULARY_SIZE 1024
#define EXPECTED_PIECE_RECORD_BYTES 27
#define PIECE_BYTES_MAXIMUM 24
#define PIECE_TABLE_HEADER_BYTES 4
#define CONTROL_PIECE_COUNT 3
#define SPECIAL_TOKEN_START_ID 3
#define SPECIAL_TOKEN_END_ID 9
#define MAX_INPUT_BYTES 128
#define ESCAPED_MAX_BYTES (3 + 3 * MAX_INPUT_BYTES)
#define SYMBOLS_MAXIMUM (1 + MAX_INPUT_BYTES)
#define SPACE_SYMBOL_LEN 3
#define ASCII_SPACE 0x20

static const volatile uint8_t *bpe_table = NULL;
static uint8_t escaped_bytes[ESCAPED_MAX_BYTES];
static uint16_t sym_offset[SYMBOLS_MAXIMUM];
static uint16_t sym_length[SYMBOLS_MAXIMUM];
static uint16_t sym_count = 0;
static uint16_t bpe_head_plus_one[256];
static uint16_t bpe_next_plus_one[EXPECTED_VOCABULARY_SIZE];

static inline const volatile uint8_t *get_piece_record(uint16_t token_id) {
    return bpe_table + PIECE_TABLE_HEADER_BYTES + (uint32_t)token_id * EXPECTED_PIECE_RECORD_BYTES;
}

void stage3_bpe_set_table(const volatile uint8_t *table_bytes) {
    bpe_table = table_bytes;
    memset(bpe_head_plus_one, 0, sizeof(bpe_head_plus_one));
    memset(bpe_next_plus_one, 0, sizeof(bpe_next_plus_one));
    if (!table_bytes) return;
    /* Build first-byte chain index in reverse so lowest token_id sits at chain head. */
    for (uint16_t token_id = EXPECTED_VOCABULARY_SIZE - 1; token_id >= CONTROL_PIECE_COUNT; --token_id) {
        const volatile uint8_t *rec = get_piece_record(token_id);
        if (rec[0] == 0) continue;
        uint8_t first = rec[1];
        bpe_next_plus_one[token_id] = bpe_head_plus_one[first];
        bpe_head_plus_one[first] = (uint16_t)(token_id + 1u);
    }
}

static inline int32_t get_piece_score(uint16_t token_id) {
    const volatile uint8_t *record = get_piece_record(token_id);
    uint16_t bits = (uint16_t)(record[1 + PIECE_BYTES_MAXIMUM] | (record[2 + PIECE_BYTES_MAXIMUM] << 8));
    int32_t score = (int32_t)bits;
    if (score >= 32768) {
        score -= 65536;
    }
    return score;
}

static int32_t find_piece_token_id(const uint8_t *bytes, uint8_t len) {
    if (len == 0) return -1;
    for (uint16_t node = bpe_head_plus_one[bytes[0]]; node; node = bpe_next_plus_one[node - 1u]) {
        uint16_t token_id = (uint16_t)(node - 1u);
        const volatile uint8_t *rec = get_piece_record(token_id);
        if (rec[0] != len) continue;
        bool match = true;
        for (uint8_t i = 1; i < len; ++i) {
            if (rec[1 + i] != bytes[i]) {
                match = false;
                break;
            }
        }
        if (match) return (int32_t)token_id;
    }
    return -1;
}

static uint8_t match_special_token(const uint8_t *bytes, uint8_t total_len, uint8_t off) {
    uint8_t best_len = 0;
    for (uint16_t tok = SPECIAL_TOKEN_START_ID; tok <= SPECIAL_TOKEN_END_ID; ++tok) {
        const volatile uint8_t *rec = get_piece_record(tok);
        uint8_t plen = rec[0];
        if (plen <= best_len || off + plen > total_len) continue;
        bool match = true;
        for (uint8_t i = 0; i < plen; ++i) {
            if (bytes[off + i] != rec[1 + i]) {
                match = false;
                break;
            }
        }
        if (match) best_len = plen;
    }
    return best_len;
}

uint8_t stage3_bpe_encode(const char *text, uint8_t text_len, uint16_t *tokens_out, uint8_t max_tokens) {
    if (!bpe_table || !text || text_len == 0 || !tokens_out || max_tokens == 0) {
        return 0;
    }
    if (text_len > MAX_INPUT_BYTES) text_len = MAX_INPUT_BYTES;

    static const uint8_t sp_space[3] = {0xE2, 0x96, 0x81};
    uint16_t esc_len = 0;
    sym_count = 0;

    memcpy(escaped_bytes, sp_space, SPACE_SYMBOL_LEN);
    sym_offset[sym_count] = 0;
    sym_length[sym_count] = SPACE_SYMBOL_LEN;
    sym_count++;
    esc_len = SPACE_SYMBOL_LEN;

    uint8_t idx = 0;
    while (idx < text_len && sym_count < SYMBOLS_MAXIMUM) {
        uint8_t b = (uint8_t)text[idx];
        if (b >= 'A' && b <= 'Z') {
            b = (uint8_t)(b + ('a' - 'A'));
        }

        uint8_t spec_len = match_special_token((const uint8_t *)text, text_len, idx);
        if (spec_len > 0) {
            memcpy(escaped_bytes + esc_len, text + idx, spec_len);
            sym_offset[sym_count] = esc_len;
            sym_length[sym_count] = spec_len;
            esc_len += spec_len;
            sym_count++;
            idx += spec_len;
            continue;
        }

        if (b == ASCII_SPACE) {
            memcpy(escaped_bytes + esc_len, sp_space, SPACE_SYMBOL_LEN);
            sym_length[sym_count] = SPACE_SYMBOL_LEN;
            esc_len += SPACE_SYMBOL_LEN;
        } else {
            escaped_bytes[esc_len] = b;
            sym_length[sym_count] = 1;
            esc_len += 1;
        }
        sym_offset[sym_count] = (uint16_t)(esc_len - sym_length[sym_count]);
        sym_count++;
        idx++;
    }

    /* Merge BPE pairs iteratively */
    while (true) {
        int32_t best_pos = -1;
        int32_t best_score = 0;
        for (uint16_t pos = 0; pos + 1 < sym_count; ++pos) {
            uint8_t mlen = (uint8_t)(sym_length[pos] + sym_length[pos + 1]);
            if (mlen > PIECE_BYTES_MAXIMUM) continue;
            int32_t mtok = find_piece_token_id(escaped_bytes + sym_offset[pos], mlen);
            if (mtok < 0) continue;
            int32_t mscore = get_piece_score((uint16_t)mtok);
            if (best_pos < 0 || mscore > best_score) {
                best_pos = pos;
                best_score = mscore;
            }
        }
        if (best_pos < 0) break;

        uint16_t left = (uint16_t)best_pos;
        sym_length[left] = (uint16_t)(sym_length[left] + sym_length[left + 1]);
        for (uint16_t k = left + 1; k + 1 < sym_count; ++k) {
            sym_offset[k] = sym_offset[k + 1];
            sym_length[k] = sym_length[k + 1];
        }
        sym_count--;
    }

    uint8_t out_cnt = 0;
    for (uint16_t s = 0; s < sym_count && out_cnt < max_tokens; ++s) {
        int32_t tok = find_piece_token_id(escaped_bytes + sym_offset[s], (uint8_t)sym_length[s]);
        if (tok >= 0) {
            tokens_out[out_cnt++] = (uint16_t)tok;
        }
    }
    return out_cnt;
}
