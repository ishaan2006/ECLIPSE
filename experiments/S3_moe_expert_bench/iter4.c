/* S3-MoE Iteration 4: Bank-local pop.s bc / cross-bank pop bc (best_opus_iter8.c) for router & up + inlined epilogue for sparse32 down. */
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

void moe4_pop_256(const uint8_t *w, unsigned int rows, const int16_t *rsums, int16_t *out);
void moe4_smc_s32(const uint8_t *w_plus_128, unsigned int rows, const int16_t *rsums, int16_t *out);
extern uint8_t moe4_pop_256_body[];
extern uint8_t moe4_acc_init_256[];
extern uint8_t moe4_s32_body[];
extern unsigned int moe4_round_add;
extern uint8_t moe4_shift_extra;
extern unsigned int moe4_s32_neg_bias2;
extern unsigned int moe4_s32_round_add;
extern uint8_t moe4_s32_shift_extra;

#define MOE4_POP_PAIR \
    "pop.s bc\n"    \
    "ld d,b\n"      \
    "ld b,0\n"      \
    "mlt bc\n"      \
    "add hl,bc\n"   \
    "ld e,0\n"      \
    "mlt de\n"      \
    "add hl,de\n"

__asm__(
    ".pushsection .text.moe_i4,\"ax\",@progbits\n"
    ".assume adl=1\n"
    "_moe4_saved_sp:\n"
    ".byte 0,0,0\n"
    ".globl _moe4_round_add\n"
    "_moe4_round_add:\n"
    ".byte 0,0,0\n"
    "_moe4_scratch:\n"
    ".byte 0,0,0,0\n"
    ".globl _moe4_shift_extra\n"
    "_moe4_shift_extra:\n"
    ".byte 0\n"
    ".globl _moe4_s32_neg_bias2\n"
    "_moe4_s32_neg_bias2:\n"
    ".byte 0,0,0\n"
    ".globl _moe4_s32_round_add\n"
    "_moe4_s32_round_add:\n"
    ".byte 0,0,0\n"
    ".globl _moe4_s32_shift_extra\n"
    "_moe4_s32_shift_extra:\n"
    ".byte 0\n"
    "_moe4_rsum_ptr:\n"
    ".byte 0,0,0\n"

    ".globl _moe4_pop_256\n"
    ".globl _moe4_pop_256_body\n"
    ".globl _moe4_acc_init_256\n"
    "_moe4_pop_256:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld a,mb\n"
    "push af\n"
    "ld hl,0\n"
    "add.sis hl,sp\n"
    "push hl\n"
    "ld (_moe4_saved_sp),sp\n"
    "ld a,(ix+11)\n"
    "ld mb,a\n"
    "ld hl,(ix+9)\n"
    "ld.sis sp,hl\n"
    "ld c,(ix+12)\n"
    "ld iy,(ix+15)\n"
    "ld ix,(ix+18)\n"
    "ld a,c\n"
    "ld sp,hl\n"
    "ld de,0\n"
    ".Lmoe4_row:\n"
    "_moe4_acc_init_256:\n"
    "ld hl,0\n"
    "_moe4_pop_256_body:\n"
    ".rept 128\n"
    MOE4_POP_PAIR
    ".endr\n"
    "add hl,hl\n"
    "ld de,(iy-1)\n"
    "ld e,0\n"
    "or a,a\n"
    "sbc hl,de\n"
    "lea iy,iy+2\n"
    "jp p,.Lmoe4_pos\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,hl\n"
    "sbc hl,de\n"
    "ld de,(_moe4_round_add)\n"
    "add hl,de\n"
    "ld (_moe4_scratch),hl\n"
    "ld hl,(_moe4_scratch+1)\n"
    "ld b,a\n"
    "ld a,(_moe4_shift_extra)\n"
    ".Lmoe4_nsh:\n"
    "srl h\n"
    "rr l\n"
    "dec a\n"
    "jr nz,.Lmoe4_nsh\n"
    "ld a,b\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,hl\n"
    "sbc hl,de\n"
    "jr .Lmoe4_store\n"
    ".Lmoe4_pos:\n"
    "ld de,(_moe4_round_add)\n"
    "add hl,de\n"
    "ld (_moe4_scratch),hl\n"
    "ld hl,(_moe4_scratch+1)\n"
    "ld b,a\n"
    "ld a,(_moe4_shift_extra)\n"
    ".Lmoe4_psh:\n"
    "srl h\n"
    "rr l\n"
    "dec a\n"
    "jr nz,.Lmoe4_psh\n"
    "ld a,b\n"
    ".Lmoe4_store:\n"
    "ld (ix+0),l\n"
    "ld (ix+1),h\n"
    "lea ix,ix+2\n"
    "ld de,0\n"
    "dec a\n"
    "jp nz,.Lmoe4_row\n"
    "ld sp,(_moe4_saved_sp)\n"
    "pop hl\n"
    "ld.sis sp,hl\n"
    "pop af\n"
    "ld mb,a\n"
    "pop af\n"
    "jp po,.Lmoe4_noei\n"
    "ei\n"
    ".Lmoe4_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"

    ".globl _moe4_smc_s32\n"
    ".globl _moe4_s32_body\n"
    "_moe4_smc_s32:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld hl,(ix+15)\n"
    "ld (_moe4_rsum_ptr),hl\n"
    "ld iy,(ix+18)\n"
    "ld a,(ix+12)\n"
    "ld ix,(ix+9)\n"
    ".Lmoe4_s32_row:\n"
    "ex af,af'\n"
    "ld hl,0\n"
    "_moe4_s32_body:\n"
    ".rept 32\n"
    "ld b,(ix+0)\n"
    "ld c,0\n"
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "ld de,256\n"
    "add ix,de\n"
    "add hl,hl\n"
    "ld de,(_moe4_s32_neg_bias2)\n"
    "add hl,de\n"
    "push hl\n"
    "ld hl,(_moe4_rsum_ptr)\n"
    "dec hl\n"
    "ld de,(hl)\n"
    "inc hl\n"
    "inc hl\n"
    "inc hl\n"
    "ld (_moe4_rsum_ptr),hl\n"
    "ld e,0\n"
    "pop hl\n"
    "or a,a\n"
    "sbc hl,de\n"
    "jp p,.Lmoe4_s32_pos\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,hl\n"
    "sbc hl,de\n"
    "ld de,(_moe4_s32_round_add)\n"
    "add hl,de\n"
    "ld (_moe4_scratch),hl\n"
    "ld hl,(_moe4_scratch+1)\n"
    "ld a,(_moe4_s32_shift_extra)\n"
    "ld b,a\n"
    ".Lmoe4_s32_nsh:\n"
    "srl h\n"
    "rr l\n"
    "djnz .Lmoe4_s32_nsh\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,hl\n"
    "sbc hl,de\n"
    "jr .Lmoe4_s32_store\n"
    ".Lmoe4_s32_pos:\n"
    "ld de,(_moe4_s32_round_add)\n"
    "add hl,de\n"
    "ld (_moe4_scratch),hl\n"
    "ld hl,(_moe4_scratch+1)\n"
    "ld a,(_moe4_s32_shift_extra)\n"
    "ld b,a\n"
    ".Lmoe4_s32_psh:\n"
    "srl h\n"
    "rr l\n"
    "djnz .Lmoe4_s32_psh\n"
    ".Lmoe4_s32_store:\n"
    "ld (iy+0),l\n"
    "ld (iy+1),h\n"
    "lea iy,iy+2\n"
    "ex af,af'\n"
    "dec a\n"
    "jp nz,.Lmoe4_s32_row\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"
);

static void patch_pop4(uint8_t *body, const uint8_t *x) {
    uint8_t *p = body;
    for (unsigned int i = 0; i < 128; ++i, p += 13) {
        p[4] = x[2 * i];
        p[9] = x[2 * i + 1];
    }
}

static void set_stream_mode(uint8_t *body, bool bank_local) {
    for (unsigned int i = 0; i < 128; ++i, body += 13) {
        body[0] = bank_local ? 0x40 : 0xc1;
        body[1] = bank_local ? 0xc1 : 0x3b;
    }
}

static void patch_sparse32(uint8_t *body, const uint8_t *idx, const uint8_t *x) {
    uint8_t *p = body;
    for (unsigned int i = 0; i < 32; ++i, p += 8) {
        p[2] = (uint8_t)((int8_t)((int)idx[i] - 128));
        p[4] = x[i];
    }
}

static void set_acc_init(uint8_t *inst, int base_bias) {
    unsigned int u = (unsigned int)(-base_bias);
    inst[1] = (uint8_t)(u & 0xFFu);
    inst[2] = (uint8_t)((u >> 8) & 0xFFu);
    inst[3] = (uint8_t)((u >> 16) & 0xFFu);
}

static void run_pop_chunk(const volatile uint8_t *w, unsigned int rows, const int16_t *rsums, int16_t *out) {
    uintptr_t start = (uintptr_t)w;
    uintptr_t end = start + rows * 256u - 1u;
    bool bank_local = (start >> 16) == (end >> 16);
    set_stream_mode(moe4_pop_256_body, bank_local);
    moe4_pop_256((const uint8_t *)w, rows, rsums, out);
}

static void run_one_moe_layer(void) {
    int sum_x = 0;
    for (unsigned int c = 0; c < 256; ++c) sum_x += x_i8[c];
    const int base_bias_256 = (sum_x << 7) + (256 << 14);
    set_acc_init(moe4_acc_init_256, base_bias_256);
    patch_pop4(moe4_pop_256_body, x_u8);

    /* 1. Router (4 x 256) */
    moe4_round_add = 1u << shifts[0];
    moe4_shift_extra = (uint8_t)(shifts[0] - 7);
    run_pop_chunk(moer_ptr, 4, row_sums + 0, outputs + 0);

    /* 2. Up (256 x 256) */
    moe4_round_add = 1u << shifts[1];
    moe4_shift_extra = (uint8_t)(shifts[1] - 7);
    run_pop_chunk(moeu_chunks[0], 128, row_sums + 4, outputs + 4);
    run_pop_chunk(moeu_chunks[1], 128, row_sums + 132, outputs + 132);

    /* 3. Top-32 Sparse Down (256 x 32) */
    int sum_h = 0;
    for (unsigned int k = 0; k < 32; ++k) sum_h += h_sparse_i8[k];
    const int base_bias_32 = (sum_h << 7) + (32 << 14);
    moe4_s32_neg_bias2 = (unsigned int)(-(2 * base_bias_32));
    moe4_s32_round_add = 1u << shifts[2];
    moe4_s32_shift_extra = (uint8_t)(shifts[2] - 7);
    patch_sparse32(moe4_s32_body, top32_idx, h_sparse_u8);
    moe4_smc_s32((const uint8_t *)moed_chunks[0] + 128, 128, row_sums + 260, outputs + 260);
    moe4_smc_s32((const uint8_t *)moed_chunks[1] + 128, 128, row_sums + 388, outputs + 388);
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
