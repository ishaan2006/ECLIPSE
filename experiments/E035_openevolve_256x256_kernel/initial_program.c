/* E035 / Stage 3 256x256 ternary matrix-vector multiply kernel (OpenEvolve seed).
 *
 * Computes outputs[row] = sum_{col=0..255} weight[row][col] * activations[col] for row in 0..255,
 * where weight[row][col] in {-1, 0, +1} is stored as uint8 (weight + 128) across two archived AppVars:
 *   T10W0 (rows 0..127, 32768 bytes) and T10W1 (rows 128..255, 32768 bytes).
 * activations[col] in [-128, 127] is stored as uint8 (act + 128) in archived AppVar T10A (256 bytes).
 * Expected int32 outputs[256] are in archived AppVar T10GO (1024 bytes).
 *
 * Timing: median 32768 Hz ticks over REPS=31 calls to run_kernel().
 * Acceptance: 0 mismatches against T10GO across all 256 rows.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define WIDTH 256
#define REPS 31

static const volatile uint8_t *weight_payload[2];
static const volatile uint8_t *activation_payload;
static const volatile uint8_t *expected_payload;
static int8_t activations[WIDTH];
static int16_t row_sums[WIDTH];
static int32_t outputs[WIDTH];
static uint32_t samples[REPS];
static volatile int32_t sink;

const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);

static int32_t read_i32(const volatile uint8_t *p) {
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

static bool load_data(void) {
    if (!find_archived_appvar_payload("T10W0", &weight_payload[0]) ||
        !find_archived_appvar_payload("T10W1", &weight_payload[1]) ||
        !find_archived_appvar_payload("T10A", &activation_payload) ||
        !find_archived_appvar_payload("T10GO", &expected_payload)) {
        eclipse_fatal_error("E035 AppVar missing", 0);
        return false;
    }
    for (unsigned int i = 0; i < WIDTH; ++i) {
        activations[i] = (int8_t)((int)activation_payload[i] - 128);
    }
    memset(row_sums, 0, sizeof(row_sums));
    for (unsigned int row = 0; row < WIDTH; ++row) {
        const volatile uint8_t *wrow = weight_payload[row >> 7] + (row & 127u) * WIDTH;
        int16_t rsum = 0;
        for (unsigned int col = 0; col < WIDTH; ++col) {
            rsum += (int8_t)((int)wrow[col] - 128);
        }
        row_sums[row] = rsum;
    }
    return true;
}

// EVOLVE-BLOCK-START
/* Optional one-time weight preprocessing (called once in setup, not timed per token).
 * Note: T10A (activation_payload / activations[]) is per-token input and must NOT be
 * pre-baked into setup tables; only weight_payload[0..1] are static weights. */
static void setup_kernel_weights(void) {
}

static void run_kernel(void) {
    int32_t sum_x = 0;
    for (unsigned int column = 0; column < WIDTH; ++column) {
        sum_x += activations[column];
    }
    for (unsigned int row = 0; row < WIDTH; ++row) {
        const uint8_t *encoded = (const uint8_t *)(weight_payload[row >> 7] + (row & 127u) * WIDTH);
        mlt_row_pointer = encoded;
        mlt_activation_pointer = (const uint8_t *)activation_payload;
        mlt_element_count = WIDTH;
        uint32_t product_sum = dot_row_mlt_sum();
        int32_t correction = 128 * ((int32_t)row_sums[row] + sum_x) + 4194304;
        outputs[row] = (int32_t)product_sum - correction;
    }
    sink = outputs[0];
}
// EVOLVE-BLOCK-END

static uint32_t compare_expected(void) {
    uint32_t mismatches = 0;
    for (unsigned int row = 0; row < WIDTH; ++row) {
        if (outputs[row] != read_i32(expected_payload + row * 4)) {
            ++mismatches;
        }
    }
    return mismatches;
}

static void sort31(uint32_t *values) {
    for (unsigned int i = 1; i < REPS; ++i) {
        uint32_t value = values[i];
        unsigned int j = i;
        while (j > 0 && values[j - 1] > value) {
            values[j] = values[j - 1];
            --j;
        }
        values[j] = value;
    }
}

int main(void) {
    eclipse_result_block_begin();
    if (!load_data()) {
        return 1;
    }
    setup_kernel_weights();
    uint32_t mismatch = 0;
    run_kernel();
    mismatch |= compare_expected();
    for (unsigned int rep = 0; rep < REPS; ++rep) {
        start_32k_tick_timer_on_timer_2();
        run_kernel();
        samples[rep] = read_32k_tick_timer_on_timer_2();
        if (compare_expected()) {
            mismatch = 1;
        }
    }
    sort31(samples);
    eclipse_result_block_record("kern_mism", mismatch);
    eclipse_result_block_record("kern_ticks", samples[REPS / 2]);
    eclipse_result_block_record("kern_min", samples[0]);
    eclipse_result_block_record("kern_max", samples[REPS - 1]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
