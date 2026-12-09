/* S3-MoE Iteration 1: SMC sparse-32 (ix+d) kernel for down (d = top32_idx[k]-128, c = h_sparse_u8[k]). */
#include <stdbool.h>
#include <stdint.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define TOTAL_OUTS 516
#define REPS 3

static const volatile uint8_t *moer_ptr;
static const volatile uint8_t *moeu_chunks[2];
static const volatile uint8_t *moed_chunks[2];
static const volatile uint8_t *moein_ptr;

static int8_t x_i8[256];
static uint8_t x_u8[256];
static uint8_t top32_idx[32];
static int8_t h_sparse_i8[32];
static uint8_t h_sparse_u8[32];
static int16_t row_sums[TOTAL_OUTS];
static int16_t expected_out[TOTAL_OUTS];
static int16_t outputs[TOTAL_OUTS];
static uint8_t shifts[3];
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
    if (!find_archived_appvar_payload("MOER", &moer_ptr) ||
        !find_archived_appvar_payload("MOEU0", &moeu_chunks[0]) ||
        !find_archived_appvar_payload("MOEU1", &moeu_chunks[1]) ||
        !find_archived_appvar_payload("MOED0", &moed_chunks[0]) ||
        !find_archived_appvar_payload("MOED1", &moed_chunks[1]) ||
        !find_archived_appvar_payload("MOEIN", &moein_ptr)) {
        eclipse_fatal_error("MOE AppVar missing", 0);
        return false;
    }
    for (unsigned int i = 0; i < 256; ++i) {
        x_i8[i] = (int8_t)moein_ptr[i];
        x_u8[i] = (uint8_t)((int)x_i8[i] + 128);
    }
    for (unsigned int i = 0; i < 3; ++i) {
        shifts[i] = moein_ptr[256 + i];
    }
    for (unsigned int i = 0; i < 32; ++i) {
        top32_idx[i] = moein_ptr[260 + i];
        h_sparse_i8[i] = (int8_t)moein_ptr[292 + i];
        h_sparse_u8[i] = (uint8_t)((int)h_sparse_i8[i] + 128);
    }
    const volatile uint8_t *rs_ptr = moein_ptr + 324;
    const volatile uint8_t *ex_ptr = moein_ptr + 324 + TOTAL_OUTS * 2;
    for (unsigned int r = 0; r < TOTAL_OUTS; ++r) {
        row_sums[r] = read_i16(rs_ptr + r * 2);
        expected_out[r] = read_i16(ex_ptr + r * 2);
    }
    return true;
}

static int row_acc_buf[256];

void moe_smc_256(const uint8_t *w, unsigned int rows, int *acc_out);
void moe_smc_sparse32(const uint8_t *w_plus_128, unsigned int rows, int *acc_out);
extern uint8_t moe_smc_256_body[];
extern uint8_t moe_smc_s32_body[];

__asm__(
    ".pushsection .text.moe_i1,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _moe_smc_256\n"
    ".globl _moe_smc_256_body\n"
    "_moe_smc_256:\n"
    "push ix\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld de,(ix+6)\n"
    "ld bc,(ix+9)\n"
    "ld ix,(ix+12)\n"
    ".Lmoe1_row:\n"
    "push bc\n"
    "ld hl,0\n"
    "_moe_smc_256_body:\n"
    ".rept 256\n"
    "ld a,(de)\n"
    "inc de\n"
    "ld b,a\n"
    "ld c,0\n"
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "ld (ix+0),hl\n"
    "lea ix,ix+3\n"
    "pop bc\n"
    "dec bc\n"
    "ld a,b\n"
    "or a,c\n"
    "jp nz,.Lmoe1_row\n"
    "pop ix\n"
    "ret\n"

    ".globl _moe_smc_sparse32\n"
    ".globl _moe_smc_s32_body\n"
    "_moe_smc_sparse32:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld iy,(ix+15)\n"  /* acc_out */
    "ld a,(ix+12)\n"   /* rows (128) */
    "ld ix,(ix+9)\n"   /* w + 128 */
    "ld de,256\n"
    ".Lmoe1_s32_row:\n"
    "ld hl,0\n"
    "_moe_smc_s32_body:\n"
    ".rept 32\n"
    "ld b,(ix+0)\n"
    "ld c,0\n"
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "add ix,de\n"
    "ld (iy+0),hl\n"
    "lea iy,iy+3\n"
    "dec a\n"
    "jp nz,.Lmoe1_s32_row\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"
);

static void patch_smc(uint8_t *body, const uint8_t *x, unsigned int count) {
    uint8_t *p = body + 4;
    for (unsigned int i = 0; i < count; ++i, p += 8) {
        *p = x[i];
    }
}

static void patch_sparse32(uint8_t *body, const uint8_t *idx, const uint8_t *x) {
    /* ld b,(ix+d) is DD 46 dd (offset at +2); ld c,imm is 0E imm (at +4). Total 8 bytes/MAC. */
    uint8_t *p = body;
    for (unsigned int i = 0; i < 32; ++i, p += 8) {
        p[2] = (uint8_t)((int8_t)((int)idx[i] - 128));
        p[4] = x[i];
    }
}

static int16_t requant_i16(int acc, int half, uint8_t shift) {
    int mag = acc < 0 ? -acc : acc;
    int rounded = (mag + half) >> shift;
    int val = acc < 0 ? -rounded : rounded;
    if (val < -32768) return -32768;
    if (val > 32767) return 32767;
    return (int16_t)val;
}

static void run_one_moe_layer(void) {
    int sum_x = 0;
    for (unsigned int c = 0; c < 256; ++c) sum_x += x_i8[c];
    const int base_bias_256 = (sum_x << 7) + (256 << 14);

    /* Patch once for both router and up (shared x_u8[256]) */
    patch_smc(moe_smc_256_body, x_u8, 256);

    /* 1. Router (4 x 256) */
    moe_smc_256((const uint8_t *)moer_ptr, 4, row_acc_buf);
    int half_r = 1 << (shifts[0] - 1);
    for (unsigned int r = 0; r < 4; ++r) {
        int acc = row_acc_buf[r] - ((int)row_sums[r] << 7) - base_bias_256;
        outputs[r] = requant_i16(acc, half_r, shifts[0]);
    }

    /* 2. Up (256 x 256) */
    int half_u = 1 << (shifts[1] - 1);
    unsigned int out_idx = 4;
    for (unsigned int ch = 0; ch < 2; ++ch) {
        moe_smc_256((const uint8_t *)moeu_chunks[ch], 128, row_acc_buf);
        for (unsigned int r = 0; r < 128; ++r, ++out_idx) {
            int acc = row_acc_buf[r] - ((int)row_sums[out_idx] << 7) - base_bias_256;
            outputs[out_idx] = requant_i16(acc, half_u, shifts[1]);
        }
    }

    /* 3. Top-32 Sparse Down (256 x 32) */
    int sum_h = 0;
    for (unsigned int k = 0; k < 32; ++k) sum_h += h_sparse_i8[k];
    const int base_bias_32 = (sum_h << 7) + (32 << 14);
    int half_d = 1 << (shifts[2] - 1);
    patch_sparse32(moe_smc_s32_body, top32_idx, h_sparse_u8);
    for (unsigned int ch = 0; ch < 2; ++ch) {
        moe_smc_sparse32((const uint8_t *)moed_chunks[ch] + 128, 128, row_acc_buf);
        for (unsigned int r = 0; r < 128; ++r, ++out_idx) {
            int acc = row_acc_buf[r] - ((int)row_sums[out_idx] << 7) - base_bias_32;
            outputs[out_idx] = requant_i16(acc, half_d, shifts[2]);
        }
    }
}

static void run_all_moe_layers(void) {
    for (unsigned int l = 0; l < 6; ++l) {
        run_one_moe_layer();
    }
    sink = outputs[0];
}

static uint32_t count_mismatches(void) {
    uint32_t mism = 0;
    for (unsigned int r = 0; r < TOTAL_OUTS; ++r) {
        if (outputs[r] != expected_out[r]) ++mism;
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
    if (!load_all()) return 1;
    uint32_t mism = 0;
    run_all_moe_layers();
    mism += count_mismatches();
    for (unsigned int rep = 0; rep < REPS; ++rep) {
        start_32k_tick_timer_on_timer_2();
        run_all_moe_layers();
        samples[rep] = read_32k_tick_timer_on_timer_2();
        if (count_mismatches()) mism += 1;
    }
    sort_samples(samples);
    eclipse_result_block_record("moe_mism", mism);
    eclipse_result_block_record("moe_ticks", samples[REPS / 2]);
    eclipse_result_block_record("moe_min", samples[0]);
    eclipse_result_block_record("moe_max", samples[REPS - 1]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
