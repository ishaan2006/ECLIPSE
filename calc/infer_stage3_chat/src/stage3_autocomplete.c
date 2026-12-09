/* calc/infer_stage3_chat/src/stage3_autocomplete.c
   S3AUTO softkey autocomplete engine using first-byte chain indexing. */

#include "stage3_autocomplete.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __ez80__
#include "../../eclipse_common/eclipse_archive_payload.h"
#endif

#define TABLE_APPVAR_NAME "S3ACO"
#define EXPECTED_WORD_COUNT 2500
#define TABLE_HEADER_BYTES 8
#define WORD_RECORD_BYTES 16
#define MAX_WORD_BYTES 15
#define NEXT_WORD_RECORD_BYTES 10

static const volatile uint8_t *table_bytes = NULL;
static uint16_t chain_head_plus_one[256];
static uint16_t chain_next_plus_one[EXPECTED_WORD_COUNT];
static bool is_chain_index_built = false;

static inline uint16_t read_uint16_le(const volatile uint8_t *bytes) {
    return (uint16_t)(bytes[0] | ((uint16_t)bytes[1] << 8));
}

static inline const volatile uint8_t *word_record_at(uint16_t word_index) {
    return table_bytes + TABLE_HEADER_BYTES + (uint32_t)word_index * WORD_RECORD_BYTES;
}

static inline const volatile uint8_t *next_word_record_at(uint16_t word_index) {
    return table_bytes + TABLE_HEADER_BYTES +
           (uint32_t)EXPECTED_WORD_COUNT * WORD_RECORD_BYTES +
           (uint32_t)word_index * NEXT_WORD_RECORD_BYTES;
}

void stage3_autocomplete_set_payload(const volatile uint8_t *payload) {
    table_bytes = payload;
    is_chain_index_built = false;
    memset(chain_head_plus_one, 0, sizeof(chain_head_plus_one));
    memset(chain_next_plus_one, 0, sizeof(chain_next_plus_one));
}

bool stage3_autocomplete_init(void) {
#ifdef __ez80__
    if (!find_archived_appvar_payload(TABLE_APPVAR_NAME, &table_bytes)) {
        return false;
    }
#endif
    if (!table_bytes) return false;

    if (!is_chain_index_built) {
        is_chain_index_built = true;
        const uint8_t *word_records = (const uint8_t *)table_bytes + TABLE_HEADER_BYTES;
        const uint8_t *record = word_records + (EXPECTED_WORD_COUNT - 1) * WORD_RECORD_BYTES;
        for (unsigned int idx_plus_one = EXPECTED_WORD_COUNT; idx_plus_one; idx_plus_one--) {
            uint8_t first_byte = record[1];
            chain_next_plus_one[idx_plus_one - 1] = chain_head_plus_one[first_byte];
            chain_head_plus_one[first_byte] = (uint16_t)idx_plus_one;
            record -= WORD_RECORD_BYTES;
        }
    }
    return true;
}

static inline uint8_t to_lower_byte(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return (uint8_t)(c + ('a' - 'A'));
    return c;
}

void stage3_autocomplete_query(const char *prefix, const char *prev_word,
                               uint16_t out_indices[STAGE3_AUTOCOMPLETE_SLOTS]) {
    if (!table_bytes) {
        for (int i = 0; i < STAGE3_AUTOCOMPLETE_SLOTS; ++i) out_indices[i] = NO_SUGGESTION_INDEX;
        return;
    }
    if (!is_chain_index_built) {
        stage3_autocomplete_init();
    }

    uint8_t prefix_len = (uint8_t)strlen(prefix);
    uint8_t prev_len = (uint8_t)strlen(prev_word);

    const char *key_bytes = prefix;
    uint8_t key_len = prefix_len;
    bool is_exact_match = false;
    if (key_len == 0) {
        key_bytes = prev_word;
        key_len = prev_len;
        is_exact_match = true;
    }

    const uint8_t *word_records = (const uint8_t *)table_bytes + TABLE_HEADER_BYTES;
    uint8_t found = 0;

    if (key_len > 0 && key_len <= MAX_WORD_BYTES) {
        char norm_key[MAX_WORD_BYTES + 1];
        for (uint8_t k = 0; k < key_len; ++k) {
            norm_key[k] = (char)to_lower_byte((uint8_t)key_bytes[k]);
        }
        norm_key[key_len] = '\0';

        uint8_t first_byte = (uint8_t)norm_key[0];
        for (unsigned int node = chain_head_plus_one[first_byte]; node; node = chain_next_plus_one[node - 1]) {
            const uint8_t *record = word_records + (node - 1) * WORD_RECORD_BYTES;
            uint8_t word_len = record[0];
            if (is_exact_match ? (word_len != key_len) : (word_len < key_len)) {
                continue;
            }
            uint8_t i = 1;
            while (i < key_len && record[1 + i] == (uint8_t)norm_key[i]) {
                i++;
            }
            if (i != key_len) {
                continue;
            }
            if (is_exact_match) {
                const volatile uint8_t *next_rec = next_word_record_at((uint16_t)(node - 1));
                for (uint8_t slot = 0; slot < STAGE3_AUTOCOMPLETE_SLOTS; slot++) {
                    out_indices[slot] = read_uint16_le(next_rec + 2 * slot);
                }
                return;
            }
            out_indices[found++] = (uint16_t)(node - 1);
            if (found == STAGE3_AUTOCOMPLETE_SLOTS) {
                return;
            }
        }
    }

    if (prefix_len > 0) {
        while (found < STAGE3_AUTOCOMPLETE_SLOTS) {
            out_indices[found++] = NO_SUGGESTION_INDEX;
        }
        return;
    }

    for (uint8_t slot = 0; slot < STAGE3_AUTOCOMPLETE_SLOTS; slot++) {
        out_indices[slot] = slot;
    }
}

void stage3_autocomplete_get_word(uint16_t word_index, char *out_buf, uint8_t max_len) {
    if (!table_bytes || word_index >= EXPECTED_WORD_COUNT || word_index == NO_SUGGESTION_INDEX) {
        out_buf[0] = '\0';
        return;
    }
    const volatile uint8_t *rec = word_record_at(word_index);
    uint8_t len = rec[0];
    if (len >= max_len) len = max_len - 1;
    for (uint8_t i = 0; i < len; ++i) {
        out_buf[i] = (char)rec[1 + i];
    }
    out_buf[len] = '\0';
}

void stage3_autocomplete_format_bar(const uint16_t indices[STAGE3_AUTOCOMPLETE_SLOTS], char *out_buf) {
    static const char *const softkey_names[STAGE3_AUTOCOMPLETE_SLOTS] = {"Y=", "WIN", "ZM", "TR", "GR"};
    uint8_t pos = 0;
    for (uint8_t slot = 0; slot < STAGE3_AUTOCOMPLETE_SLOTS; slot++) {
        if (slot > 0) out_buf[pos++] = ' ';
        const char *kname = softkey_names[slot];
        while (*kname) out_buf[pos++] = *kname++;
        out_buf[pos++] = ':';

        uint16_t idx = indices[slot];
        if (idx == NO_SUGGESTION_INDEX || !table_bytes) {
            out_buf[pos++] = '-';
        } else {
            const volatile uint8_t *rec = word_record_at(idx);
            uint8_t len = rec[0];
            uint8_t max_chars = 4;
            if (len > max_chars) len = max_chars;
            for (uint8_t i = 0; i < len; ++i) {
                char ch = (char)rec[1 + i];
                if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
                out_buf[pos++] = ch;
            }
        }
    }
    out_buf[pos] = '\0';
}
