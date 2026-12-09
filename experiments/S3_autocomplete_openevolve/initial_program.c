/* calc/stage3_autocomplete/src/main.c
   S3-T13: program S3AUTO loads the Stage 3 autocomplete AppVar (S3ACO, 2,500 frequency-ranked words + 5-slot
   next-word indices) and verifies 100 golden prefix / next-word lookups (AppVar S3ACG) plus softkey bar
   labels for y=, window, zoom, trace, graph. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <ti/screen.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_cycle_timer.h"

#define TABLE_APPVAR_NAME "S3ACO"
#define GOLDEN_APPVAR_NAME "S3ACG"
#define EXPECTED_WORD_COUNT 2500
#define EXPECTED_SUGGESTION_SLOTS 5
#define NO_SUGGESTION_INDEX 0xFFFFu
#define TABLE_HEADER_BYTES 8
#define WORD_RECORD_BYTES 16
#define MAX_WORD_BYTES 15
#define NEXT_WORD_RECORD_BYTES 10
#define GOLDEN_HEADER_BYTES 4
#define EXPECTED_CASE_COUNT 100
#define EXPECTED_GOLDEN_RECORD_BYTES 42
#define FNV1A_32_OFFSET_BASIS 2166136261UL
#define FNV1A_32_PRIME 16777619UL

static const volatile uint8_t *table_bytes;
static const volatile uint8_t *golden_bytes;

static uint16_t read_uint16_le(const volatile uint8_t *bytes) {
    return (uint16_t)(bytes[0] | (bytes[1] << 8));
}

static void fnv1a_32_add_byte(uint32_t *hash, uint8_t byte_value) {
    *hash ^= byte_value;
    *hash *= FNV1A_32_PRIME;
}

static const volatile uint8_t *word_record_at(uint16_t word_index) {
    return table_bytes + TABLE_HEADER_BYTES + (uint32_t)word_index * WORD_RECORD_BYTES;
}

static const volatile uint8_t *next_word_record_at(uint16_t word_index) {
    return table_bytes + TABLE_HEADER_BYTES +
           (uint32_t)EXPECTED_WORD_COUNT * WORD_RECORD_BYTES +
           (uint32_t)word_index * NEXT_WORD_RECORD_BYTES;
}

// EVOLVE-BLOCK-START
static bool word_starts_with(uint16_t word_index, const volatile uint8_t *prefix_bytes, uint8_t prefix_len) {
    const volatile uint8_t *record = word_record_at(word_index);
    uint8_t word_len = record[0];
    if (word_len < prefix_len) {
        return false;
    }
    for (uint8_t i = 0; i < prefix_len; i++) {
        if (record[1 + i] != prefix_bytes[i]) {
            return false;
        }
    }
    return true;
}

static bool word_equals(uint16_t word_index, const volatile uint8_t *query_bytes, uint8_t query_len) {
    const volatile uint8_t *record = word_record_at(word_index);
    if (record[0] != query_len) {
        return false;
    }
    for (uint8_t i = 0; i < query_len; i++) {
        if (record[1 + i] != query_bytes[i]) {
            return false;
        }
    }
    return true;
}

static void lookup_suggestions_for_query(
    const volatile uint8_t *prefix_bytes,
    uint8_t prefix_len,
    const volatile uint8_t *prev_bytes,
    uint8_t prev_len,
    uint16_t *out_indices
) {
    if (prefix_len > 0) {
        uint8_t found = 0;
        for (uint16_t idx = 0; idx < EXPECTED_WORD_COUNT; idx++) {
            if (word_starts_with(idx, prefix_bytes, prefix_len)) {
                out_indices[found++] = idx;
                if (found == EXPECTED_SUGGESTION_SLOTS) {
                    break;
                }
            }
        }
        while (found < EXPECTED_SUGGESTION_SLOTS) {
            out_indices[found++] = NO_SUGGESTION_INDEX;
        }
        return;
    }

    if (prev_len > 0) {
        for (uint16_t idx = 0; idx < EXPECTED_WORD_COUNT; idx++) {
            if (word_equals(idx, prev_bytes, prev_len)) {
                const volatile uint8_t *next_rec = next_word_record_at(idx);
                for (uint8_t slot = 0; slot < EXPECTED_SUGGESTION_SLOTS; slot++) {
                    out_indices[slot] = read_uint16_le(next_rec + 2 * slot);
                }
                return;
            }
        }
    }

    for (uint8_t slot = 0; slot < EXPECTED_SUGGESTION_SLOTS; slot++) {
        out_indices[slot] = slot;
    }
}
// EVOLVE-BLOCK-END

static uint8_t format_softkey_bar_line(const uint16_t *suggestion_indices, char *out_buf) {
    static const char *const softkey_names[EXPECTED_SUGGESTION_SLOTS] = {"Y=", "WIN", "ZM", "TRC", "GRF"};
    uint8_t pos = 0;
    for (uint8_t slot = 0; slot < EXPECTED_SUGGESTION_SLOTS; slot++) {
        if (slot > 0) {
            out_buf[pos++] = ',';
        }
        const char *kname = softkey_names[slot];
        while (*kname) {
            out_buf[pos++] = *kname++;
        }
        out_buf[pos++] = ':';
        uint16_t word_idx = suggestion_indices[slot];
        if (word_idx >= EXPECTED_WORD_COUNT) {
            out_buf[pos++] = '-';
        } else {
            const volatile uint8_t *record = word_record_at(word_idx);
            uint8_t word_len = record[0];
            if (word_len > 6) {
                word_len = 6;
            }
            for (uint8_t b = 0; b < word_len; b++) {
                uint8_t ch = record[1 + b];
                if (ch >= 'a' && ch <= 'z') {
                    ch = (uint8_t)(ch - 'a' + 'A');
                }
                out_buf[pos++] = (char)ch;
            }
        }
    }
    out_buf[pos] = '\0';
    return pos;
}

int main(void) {
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload(TABLE_APPVAR_NAME, &table_bytes)) {
        eclipse_fatal_error("S3ACO appvar not found", 0);
    }
    if (!find_archived_appvar_payload(GOLDEN_APPVAR_NAME, &golden_bytes)) {
        eclipse_fatal_error("S3ACG appvar not found", 0);
    }
    if (table_bytes[0] != 'S' || table_bytes[1] != '3' || table_bytes[2] != 'A' || table_bytes[3] != 'C' ||
        read_uint16_le(table_bytes + 4) != EXPECTED_WORD_COUNT ||
        read_uint16_le(table_bytes + 6) != EXPECTED_SUGGESTION_SLOTS) {
        eclipse_fatal_error("S3ACO header mismatch", read_uint16_le(table_bytes + 4));
    }
    if (read_uint16_le(golden_bytes) != EXPECTED_CASE_COUNT ||
        read_uint16_le(golden_bytes + 2) != EXPECTED_GOLDEN_RECORD_BYTES) {
        eclipse_fatal_error("S3ACG header mismatch", read_uint16_le(golden_bytes));
    }

    uint32_t mismatch_count = 0;
    uint32_t first_mismatch_index = EXPECTED_CASE_COUNT;
    uint32_t suggestions_fnv1a32 = FNV1A_32_OFFSET_BASIS;
    uint32_t bar_labels_fnv1a32 = FNV1A_32_OFFSET_BASIS;
    uint32_t lookup_cpu_cycles_total = 0; /* Timer 2 at 48 MHz, summed over the 100 lookup calls */
    char bar_line[64];

    for (uint16_t case_idx = 0; case_idx < EXPECTED_CASE_COUNT; case_idx++) {
        const volatile uint8_t *record = golden_bytes + GOLDEN_HEADER_BYTES + (uint32_t)case_idx * EXPECTED_GOLDEN_RECORD_BYTES;
        uint8_t prefix_len = record[0];
        const volatile uint8_t *prefix_bytes = record + 1;
        uint8_t prev_len = record[1 + MAX_WORD_BYTES];
        const volatile uint8_t *prev_bytes = record + 2 + MAX_WORD_BYTES;
        const volatile uint8_t *expected_bytes = record + 2 + 2 * MAX_WORD_BYTES;

        uint16_t computed_indices[EXPECTED_SUGGESTION_SLOTS];
        start_cpu_cycle_counter_on_timer_2();
        lookup_suggestions_for_query(prefix_bytes, prefix_len, prev_bytes, prev_len, computed_indices);
        lookup_cpu_cycles_total += read_cpu_cycle_counter_on_timer_2();

        bool case_mismatches = false;
        for (uint8_t slot = 0; slot < EXPECTED_SUGGESTION_SLOTS; slot++) {
            uint16_t expected_idx = read_uint16_le(expected_bytes + 2 * slot);
            if (computed_indices[slot] != expected_idx) {
                case_mismatches = true;
            }
            fnv1a_32_add_byte(&suggestions_fnv1a32, (uint8_t)(computed_indices[slot] & 0xFFu));
            fnv1a_32_add_byte(&suggestions_fnv1a32, (uint8_t)(computed_indices[slot] >> 8));
        }
        if (case_mismatches) {
            mismatch_count++;
            if (first_mismatch_index == EXPECTED_CASE_COUNT) {
                first_mismatch_index = case_idx;
            }
        }

        if (case_idx > 0) {
            fnv1a_32_add_byte(&bar_labels_fnv1a32, (uint8_t)'|');
        }
        uint8_t bar_len = format_softkey_bar_line(computed_indices, bar_line);
        for (uint8_t b = 0; b < bar_len; b++) {
            fnv1a_32_add_byte(&bar_labels_fnv1a32, (uint8_t)bar_line[b]);
        }
    }

    os_ClrHome();
    os_PutStrFull("S3AUTO: 100 PREFIX CHECKS");
    os_NewLine();
    os_PutStrFull(bar_line);

    eclipse_result_block_record("case_count", EXPECTED_CASE_COUNT);
    eclipse_result_block_record("word_count", EXPECTED_WORD_COUNT);
    eclipse_result_block_record("mismatch_count", mismatch_count);
    eclipse_result_block_record("first_mism_idx", first_mismatch_index);
    eclipse_result_block_record("sugg_fnv1a32", suggestions_fnv1a32);
    eclipse_result_block_record("bar_fnv1a32", bar_labels_fnv1a32);
    eclipse_result_block_record("lookup_cycles", lookup_cpu_cycles_total);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
