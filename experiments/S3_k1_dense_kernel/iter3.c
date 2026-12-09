/* S3-K1 Iteration 3: Self-modifying `ld c, imm8` (I170) for x_u8[i], 8 bytes/MAC, zero x_u8 reads in inner loop. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define MAX_COLS 256
#define TOTAL_ROWS 1600
#define REPS 5

static const volatile uint8_t *gp_chunks[2];
static const volatile uint8_t *kp_ptr;
static const volatile uint8_t *op_ptr;
static const volatile uint8_t *th_chunks[8];
static const volatile uint8_t *k1in_ptr;

static int8_t x_i8[MAX_COLS];
static uint8_t x_u8[MAX_COLS];
static int16_t row_sums[TOTAL_ROWS];
static int16_t expected_out[TOTAL_ROWS];
static int16_t outputs[TOTAL_ROWS];
static uint8_t shifts[4];
static uint32_t samples[REPS];
static volatile int16_t sink;

const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);

static int16_t read_i16(const volatile uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static bool load_all(void) {
    char name[8];
    if (!find_archived_appvar_payload("K1GP0", &gp_chunks[0]) ||
        !find_archived_appvar_payload("K1GP1", &gp_chunks[1]) ||
        !find_archived_appvar_payload("K1KP", &kp_ptr) ||
        !find_archived_appvar_payload("K1OP", &op_ptr) ||
        !find_archived_appvar_payload("K1IN", &k1in_ptr)) {
        eclipse_fatal_error("K1 AppVar missing", 0);
        return false;
    }
    for (unsigned int c = 0; c < 8; ++c) {
        strcpy(name, "K1TH0");
        name[4] = (char)('0' + c);
        if (!find_archived_appvar_payload(name, &th_chunks[c])) {
            eclipse_fatal_error("K1TH AppVar missing", c);
            return false;
        }
    }
    for (unsigned int i = 0; i < MAX_COLS; ++i) {
        x_i8[i] = (int8_t)k1in_ptr[i];
        x_u8[i] = (uint8_t)((int)x_i8[i] + 128);
    }
    for (unsigned int i = 0; i < 4; ++i) {
        shifts[i] = k1in_ptr[256 + i];
    }
    const volatile uint8_t *rs_ptr = k1in_ptr + 260;
    const volatile uint8_t *ex_ptr = k1in_ptr + 260 + TOTAL_ROWS * 2;
    for (unsigned int r = 0; r < TOTAL_ROWS; ++r) {
        row_sums[r] = read_i16(rs_ptr + r * 2);
        expected_out[r] = read_i16(ex_ptr + r * 2);
    }
    return true;
}

// EVOLVE-BLOCK-START
/* Fast-call wrapper: w passed in HL? Keep standard C ABI (w on stack) for simplicity first. */
unsigned int k1_smc_64(const uint8_t *w);
unsigned int k1_smc_256(const uint8_t *w);
extern uint8_t k1_smc_64_body[];
extern uint8_t k1_smc_256_body[];

__asm__(
    ".pushsection .text.k1_smc,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _k1_smc_64\n"
    ".globl _k1_smc_64_body\n"
    "_k1_smc_64:\n"
    "pop bc\n"
    "pop de\n"         /* DE = w */
    "push de\n"
    "push bc\n"
    "ld hl,0\n"
    "_k1_smc_64_body:\n"
    ".rept 64\n"
    "ld a,(de)\n"
    "inc de\n"
    "ld b,a\n"
    "ld c,0\n"         /* imm8 at offset +4 of each 8-byte step */
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "ret\n"

    ".globl _k1_smc_256\n"
    ".globl _k1_smc_256_body\n"
    "_k1_smc_256:\n"
    "pop bc\n"
    "pop de\n"         /* DE = w */
    "push de\n"
    "push bc\n"
    "ld hl,0\n"
    "_k1_smc_256_body:\n"
    ".rept 256\n"
    "ld a,(de)\n"
    "inc de\n"
    "ld b,a\n"
    "ld c,0\n"         /* imm8 at offset +4 of each 8-byte step */
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "ret\n"
    ".popsection\n"
);

static void patch_smc(uint8_t *body, const uint8_t *x, unsigned int count) {
    uint8_t *p = body + 4;
    for (unsigned int i = 0; i < count; ++i, p += 8) {
        *p = x[i];
    }
}

static void k1_dense_layer(const volatile uint8_t * const *chunks, unsigned int chunk_rows,
                           unsigned int rows, unsigned int cols, uint8_t shift,
                           const int16_t *rsums, int16_t *out) {
    int sum_x = 0;
    for (unsigned int c = 0; c < cols; ++c) {
        sum_x += x_i8[c];
    }
    if (cols == 256) {
        patch_smc(k1_smc_256_body, x_u8, 256);
    } else {
        patch_smc(k1_smc_64_body, x_u8, 64);
    }
    const int base_bias = (sum_x << 7) + ((int)cols << 14);
    const int half = 1 << (shift - 1);
    const unsigned int num_chunks = rows / chunk_rows;
    unsigned int out_idx = 0;
    for (unsigned int ch = 0; ch < num_chunks; ++ch) {
        const uint8_t *wrow = (const uint8_t *)chunks[ch];
        for (unsigned int r = 0; r < chunk_rows; ++r, ++out_idx, wrow += cols) {
            unsigned int prod = (cols == 256) ? k1_smc_256(wrow) : k1_smc_64(wrow);
            int acc = (int)prod - ((int)rsums[out_idx] << 7) - base_bias;
            int mag = acc < 0 ? -acc : acc;
            int rounded = (mag + half) >> shift;
            int val = acc < 0 ? -rounded : rounded;
            if (val < -32768) val = -32768;
            else if (val > 32767) val = 32767;
            out[out_idx] = (int16_t)val;
        }
    }
}

static void run_all_k1_layers(void) {
    k1_dense_layer(gp_chunks, 128, 256, 256, shifts[0], row_sums + 0, outputs + 0);
    k1_dense_layer(&kp_ptr, 64, 64, 256, shifts[1], row_sums + 256, outputs + 256);
    k1_dense_layer(&op_ptr, 256, 256, 64, shifts[2], row_sums + 320, outputs + 320);
    k1_dense_layer(th_chunks, 128, 1024, 256, shifts[3], row_sums + 576, outputs + 576);
    sink = outputs[0];
}
// EVOLVE-BLOCK-END

static uint32_t count_mismatches(void) {
    uint32_t mism = 0;
    for (unsigned int r = 0; r < TOTAL_ROWS; ++r) {
        if (outputs[r] != expected_out[r]) {
            ++mism;
        }
    }
    return mism;
}

static void sort_samples(uint32_t *values) {
    for (unsigned int i = 1; i < REPS; ++i) {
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
    if (!load_all()) {
        return 1;
    }
    uint32_t mism = 0;
    run_all_k1_layers();
    mism += count_mismatches();
    for (unsigned int rep = 0; rep < REPS; ++rep) {
        start_32k_tick_timer_on_timer_2();
        run_all_k1_layers();
        samples[rep] = read_32k_tick_timer_on_timer_2();
        if (count_mismatches()) {
            mism += 1;
        }
    }
    sort_samples(samples);
    eclipse_result_block_record("k1_mism", mism);
    eclipse_result_block_record("k1_ticks", samples[REPS / 2]);
    eclipse_result_block_record("k1_min", samples[0]);
    eclipse_result_block_record("k1_max", samples[REPS - 1]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
