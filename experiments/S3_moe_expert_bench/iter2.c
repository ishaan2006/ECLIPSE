/* S3-MoE Iteration 2: Port SP-streamed pop bc + dec sp + fused doubled-acc epilogue for router & up + SMC sparse32 down. */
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

void moe2_pop_256(const uint8_t *w, unsigned int rows, const int16_t *rsums, int16_t *out);
void moe2_smc_s32(const uint8_t *w_plus_128, unsigned int rows, int *acc_out);
extern uint8_t moe2_pop_256_body[];
extern uint8_t moe2_s32_body[];

unsigned int moe2_neg_bias2;
unsigned int moe2_round_add;
uint8_t moe2_shift_extra;
uint32_t moe2_saved_sp;
uint8_t moe2_scratch[4];

#define MOE2_POP_PAIR \
    "pop bc\n"      \
    "ld d,b\n"      \
    "ld b,0\n"      \
    "mlt bc\n"      \
    "add hl,bc\n"   \
    "ld e,0\n"      \
    "mlt de\n"      \
    "add hl,de\n"   \
    "dec sp\n"

__asm__(
    ".pushsection .text.moe_i2,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _moe2_pop_256\n"
    ".globl _moe2_pop_256_body\n"
    "_moe2_pop_256:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld hl,(ix+9)\n"
    "ld a,(ix+12)\n"
    "ld iy,(ix+15)\n"
    "ld ix,(ix+18)\n"
    "ex af,af'\n"
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld (_moe2_saved_sp),sp\n"
    "ld sp,hl\n"
    "ld de,0\n"
    ".Lmoe2_row:\n"
    "ld hl,0\n"
    "_moe2_pop_256_body:\n"
    ".rept 128\n"
    MOE2_POP_PAIR
    ".endr\n"
    "add hl,hl\n"
    "ld de,(_moe2_neg_bias2)\n"
    "add hl,de\n"
    "ld de,(iy-1)\n"
    "ld e,0\n"
    "or a,a\n"
    "sbc hl,de\n"
    "lea iy,iy+2\n"
    "jp p,.Lmoe2_pos\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,hl\n"
    "sbc hl,de\n"
    "ld de,(_moe2_round_add)\n"
    "add hl,de\n"
    "ld (_moe2_scratch),hl\n"
    "ld hl,(_moe2_scratch+1)\n"
    "ld a,(_moe2_shift_extra)\n"
    "ld b,a\n"
    ".Lmoe2_nsh:\n"
    "srl h\n"
    "rr l\n"
    "djnz .Lmoe2_nsh\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,hl\n"
    "sbc hl,de\n"
    "jr .Lmoe2_store\n"
    ".Lmoe2_pos:\n"
    "ld de,(_moe2_round_add)\n"
    "add hl,de\n"
    "ld (_moe2_scratch),hl\n"
    "ld hl,(_moe2_scratch+1)\n"
    "ld a,(_moe2_shift_extra)\n"
    "ld b,a\n"
    ".Lmoe2_psh:\n"
    "srl h\n"
    "rr l\n"
    "djnz .Lmoe2_psh\n"
    ".Lmoe2_store:\n"
    "ld (ix+0),l\n"
    "ld (ix+1),h\n"
    "lea ix,ix+2\n"
    "ex af,af'\n"
    "dec a\n"
    "ex af,af'\n"
    "jp nz,.Lmoe2_row\n"
    "ld sp,(_moe2_saved_sp)\n"
    "pop af\n"
    "jp po,.Lmoe2_noei\n"
    "ei\n"
    ".Lmoe2_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"

    ".globl _moe2_smc_s32\n"
    ".globl _moe2_s32_body\n"
    "_moe2_smc_s32:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld iy,(ix+15)\n"
    "ld a,(ix+12)\n"
    "ld ix,(ix+9)\n"
    "ld de,256\n"
    ".Lmoe2_s32_row:\n"
    "ld hl,0\n"
    "_moe2_s32_body:\n"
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
    "jp nz,.Lmoe2_s32_row\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"
);

static void patch_pop_256(uint8_t *body, const uint8_t *x) {
    /* Pair offsets: ld b,imm at +3, ld e,imm at +8, stride 13 bytes */
    uint8_t *p = body;
    for (unsigned int i = 0; i < 128; ++i, p += 13) {
        p[3] = x[2 * i];
        p[8] = x[2 * i + 1];
    }
}

static void patch_sparse32(uint8_t *body, const uint8_t *idx, const uint8_t *x) {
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
    moe2_neg_bias2 = (unsigned int)(-(2 * base_bias_256));

    patch_pop_256(moe2_pop_256_body, x_u8);

    /* 1. Router (4 x 256) */
    moe2_round_add = 1u << shifts[0];
    moe2_shift_extra = (uint8_t)(shifts[0] - 7);
    moe2_pop_256((const uint8_t *)moer_ptr, 4, row_sums + 0, outputs + 0);

    /* 2. Up (256 x 256) */
    moe2_round_add = 1u << shifts[1];
    moe2_shift_extra = (uint8_t)(shifts[1] - 7);
    moe2_pop_256((const uint8_t *)moeu_chunks[0], 128, row_sums + 4, outputs + 4);
    moe2_pop_256((const uint8_t *)moeu_chunks[1], 128, row_sums + 132, outputs + 132);

    /* 3. Top-32 Sparse Down (256 x 32) */
    int sum_h = 0;
    for (unsigned int k = 0; k < 32; ++k) sum_h += h_sparse_i8[k];
    const int base_bias_32 = (sum_h << 7) + (32 << 14);
    int half_d = 1 << (shifts[2] - 1);
    patch_sparse32(moe2_s32_body, top32_idx, h_sparse_u8);
    unsigned int out_idx = 260;
    for (unsigned int ch = 0; ch < 2; ++ch) {
        moe2_smc_s32((const uint8_t *)moed_chunks[ch] + 128, 128, row_acc_buf);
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
