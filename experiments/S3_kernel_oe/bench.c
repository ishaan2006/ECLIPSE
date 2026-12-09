#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "stage3_archive_loader.c"
#include "fixtures.h"

int s3_decode_group(const uint8_t *, uint8_t *, const uint8_t *);

static Stage3XPrep xp;
static uint8_t decoded[32];
static uint8_t lut[16] __attribute__((aligned(16)));
static uint32_t samples[31];

static unsigned int pass(void) {
    unsigned int mismatches = 0;
#if TARGET == 0
    for (unsigned int i = 0; i < sizeof(dot_expected) / sizeof(*dot_expected); ++i)
        mismatches += (unsigned int)s3_dot_u8u8(dot_a[i], dot_b[i], dot_sizes[i]) != dot_expected[i];
#elif TARGET == 1
    for (unsigned int i = 0; i < sizeof(decode_expected) / sizeof(*decode_expected); ++i) {
        memcpy(lut, decode_lut[i], sizeof(lut));
        unsigned int sum = s3_decode_group(decode_packed[i], decoded, lut);
        mismatches += sum != decode_sum[i];
        mismatches += memcmp(decoded, decode_expected[i], sizeof(decoded)) != 0;
    }
#else
    for (unsigned int i = 0; i < sizeof(rows) / sizeof(*rows); ++i) {
        int32_t acc = 0;
        uint8_t shift = 0;
        int status = stage3_dot_row_impl(NULL, rows[i].name, rows[i].row, 256, &xp, &acc, &shift);
        mismatches += status != STAGE3_MODEL_OK || acc != rows[i].acc || shift != rows[i].shift;
    }
#endif
    return mismatches;
}

int main(void) {
    eclipse_result_block_begin();
#if TARGET == 2
    if (!find_archived_appvar_payload("S3W00", &appvar_payloads[0]) ||
        !find_archived_appvar_payload("S3W01", &appvar_payloads[1])) {
        eclipse_fatal_error("Missing weights", 0);
        return 1;
    }
    build_wu_table();
    for (unsigned int i = 0; i < 256; ++i) {
        uint16_t word = (uint16_t)activation[i];
        xp.xl[i] = (uint8_t)word;
        xp.xh[i] = (uint8_t)((word >> 8) ^ 128);
        xp.xhl[2*i] = xp.xh[i];
        xp.xhl[2*i+1] = xp.xl[i];
        xp.sum_xl += xp.xl[i];
        xp.sum_xh += xp.xh[i];
    }
#endif
    unsigned int mismatches = pass();
    start_cpu_cycle_counter_on_timer_2();
    for (unsigned int i = 0; i < 31; ++i) {
        uint32_t start = read_cpu_cycle_counter_on_timer_2();
        unsigned int mismatch = pass();
        uint32_t end = read_cpu_cycle_counter_on_timer_2();
        mismatches += mismatch;
        samples[i] = (end - start) & 0xffffff;
    }
    for (unsigned int i = 1; i < 31; ++i) {
        uint32_t entry = samples[i];
        unsigned int j = i;
        while (j && samples[j-1] > entry) { samples[j] = samples[j-1]; --j; }
        samples[j] = entry;
    }
    eclipse_result_block_record("mismatches", mismatches);
    eclipse_result_block_record("median", samples[15]);
    eclipse_result_block_record("minimum", samples[0]);
    eclipse_result_block_record("maximum", samples[30]);
    eclipse_result_block_record("iqr", samples[23] - samples[7]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
