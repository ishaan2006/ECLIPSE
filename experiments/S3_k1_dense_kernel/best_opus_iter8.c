/* S3-K1: archive-streamed INT8 dot products with fused signed requantization. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define MAX_COLS 256
#define TOTAL_ROWS 1600
#define REPS 31

static const volatile uint8_t *gp_chunks[2];
static const volatile uint8_t *kp_ptr;
static const volatile uint8_t *op_ptr;
static const volatile uint8_t *th_chunks[8];
static const volatile uint8_t *k1in_ptr;

static int8_t x_i8[MAX_COLS];
static uint8_t x_u8[MAX_COLS];
_Static_assert(sizeof(int) == 3, "K1 row corrections use a 24-bit stride");
static int row_corrections[TOTAL_ROWS];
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
        row_corrections[r] = -128 * (int)read_i16(rs_ptr + r * 2);
        expected_out[r] = read_i16(ex_ptr + r * 2);
    }
    return true;
}

// EVOLVE-BLOCK-START
/* Bank-local weights use POP.SIS BC (C=w0, B=w1). Crossing chunks use the long stack.
   13 code bytes per 2 MACs (6.5 B/MAC) vs 8 B/MAC. Interrupts off while SP is in flash.
   The accumulator starts at -128 * sum(x_u8). Add the precomputed signed
   row correction (-128 * sum(w_i8)) after the unsigned dot product.
   The intermediate arithmetic is modulo 2^24. The final signed dot product
   has magnitude <= 256 * 128 * 128 = 2^22. Round ties away from zero with
   (v + 2^(shift-1) - (v < 0)) >> shift. For shifts 8..16 this fits int16. */
void k1_smc_chunk_64(const uint8_t *w, unsigned int rows, const int *corrections, int16_t *out);
void k1_smc_chunk_256(const uint8_t *w, unsigned int rows, const int *corrections, int16_t *out);
extern uint8_t k1_smc_64_body[];
extern uint8_t k1_smc_256_body[];
extern uint8_t k1_acc_init_64[], k1_acc_init_256[];
#define K1_DECLARE_SHIFT_ASM(tag) \
    extern uint8_t k1_round_load_##tag[], k1_shift_jump_##tag[], k1_shift_end_##tag[]
K1_DECLARE_SHIFT_ASM(n64);
K1_DECLARE_SHIFT_ASM(p64);
K1_DECLARE_SHIFT_ASM(n256);
K1_DECLARE_SHIFT_ASM(p256);

#define K1_POP_PAIR_ASM \
    "pop.sis bc\n"      \
    "ld d,b\n"      \
    "ld b,0\n"      \
    "mlt bc\n"      \
    "add hl,bc\n"   \
    "ld e,0\n"      \
    "mlt de\n"      \
    "add hl,de\n"

#define K1_POP_PROLOGUE_ASM(tag) \
    "push ix\n"                     \
    "push iy\n"                     \
    "ld ix,0\n"                     \
    "add ix,sp\n"                   \
    "ld a,i\n"                      \
    "push af\n"                     \
    "di\n"                          \
    "ld a,mb\n"                     \
    "push af\n"                     \
    "ld hl,0\n"                     \
    "add.sis hl,sp\n"               \
    "push hl\n"                     \
    "ld (_k1_pop_saved_sp),sp\n"    \
    "ld a,(ix+11)\n"                \
    "ld mb,a\n"                     \
    "ld hl,(ix+9)\n"                \
    "ld.sis sp,hl\n"                \
    "ld c,(ix+12)\n"                \
    "ld iy,(ix+15)\n"               \
    "ld ix,(ix+18)\n"               \
    "ld a,c\n"                      \
    "ld sp,hl\n"                    \
    "ld de,0\n"

#define K1_ROUND_SHIFT_ASM(tag, high_shift) \
    ".globl _k1_round_load_" tag "\n" \
    "_k1_round_load_" tag ":\n"    \
    "ld de,0\n"                     \
    "add hl,de\n"                 \
    "ld (_k1_scratch),hl\n"         \
    "ld hl,(_k1_scratch+1)\n"       \
    ".globl _k1_shift_jump_" tag "\n" \
    "_k1_shift_jump_" tag ":\n"    \
    "jp _k1_shift_end_" tag "\n"   \
    ".rept 9\n"                    \
    high_shift " h\n"               \
    "rr l\n"                       \
    ".endr\n"                      \
    ".globl _k1_shift_end_" tag "\n" \
    "_k1_shift_end_" tag ":\n"

#define K1_POP_EPILOGUE_ASM(tag) \
    "ld de,(iy+0)\n"                \
    "or a,a\n"                      \
    "adc hl,de\n"                   \
    "lea iy,iy+3\n"                 \
    "jp p,.Lk1_pos_" tag "\n"       \
    "dec hl\n"                    \
    K1_ROUND_SHIFT_ASM("n" tag, "sra") \
    "jr .Lk1_store_" tag "\n"       \
    ".Lk1_pos_" tag ":\n"           \
    K1_ROUND_SHIFT_ASM("p" tag, "srl") \
    ".Lk1_store_" tag ":\n"         \
    "ld (ix+0),l\n"                 \
    "ld (ix+1),h\n"                 \
    "lea ix,ix+2\n"                 \
    "dec a\n"                       \
    "jp nz,.Lk1_pop_row_" tag "\n"  \
    "ld sp,(_k1_pop_saved_sp)\n"    \
    "pop hl\n"                      \
    "ld.sis sp,hl\n"                \
    "pop af\n"                      \
    "ld mb,a\n"                     \
    "pop af\n"                      \
    "jp po,.Lk1_pop_noei_" tag "\n" \
    "ei\n"                          \
    ".Lk1_pop_noei_" tag ":\n"      \
    "pop iy\n"                      \
    "pop ix\n"                      \
    "ret\n"

__asm__(
    ".pushsection .text.k1_smc_chunk,\"ax\",@progbits\n"
    ".assume adl=1\n"
    "_k1_pop_saved_sp:\n"
    ".byte 0,0,0\n"
    "_k1_scratch:\n"
    ".byte 0,0,0,0\n"
    ".globl _k1_smc_chunk_64\n"
    ".globl _k1_smc_64_body\n"
    "_k1_smc_chunk_64:\n"
    K1_POP_PROLOGUE_ASM("64")
    ".Lk1_pop_row_64:\n"
    ".globl _k1_acc_init_64\n"
    "_k1_acc_init_64:\n"
    "ld hl,0\n"
    "_k1_smc_64_body:\n"
    ".rept 32\n"
    K1_POP_PAIR_ASM
    ".endr\n"
    K1_POP_EPILOGUE_ASM("64")

    ".globl _k1_smc_chunk_256\n"
    ".globl _k1_smc_256_body\n"
    "_k1_smc_chunk_256:\n"
    K1_POP_PROLOGUE_ASM("256")
    ".Lk1_pop_row_256:\n"
    ".globl _k1_acc_init_256\n"
    "_k1_acc_init_256:\n"
    "ld hl,0\n"
    "_k1_smc_256_body:\n"
    ".rept 128\n"
    K1_POP_PAIR_ASM
    ".endr\n"
    K1_POP_EPILOGUE_ASM("256")
    ".popsection\n"
);

/* Pair block = 13 bytes: x[2i] immediate at +4 (ld b,n), x[2i+1] immediate at +9 (ld e,n). */
unsigned patch_smc(uint8_t *body, const uint8_t *x, unsigned int pairs);
__asm__(
    ".pushsection .text.k1_patch,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _patch_smc\n"
    "_patch_smc:\n"
    "push ix\n"
    "push iy\n"
    "ld iy,0\n"
    "add iy,sp\n"
    "ld ix,(iy+9)\n"
    "ld a,(iy+15)\n"
    "ld iy,(iy+12)\n"
    "ld de,0\n"
    "ld hl,0\n"
    ".Lk1_patch_pair:\n"
    "ld e,(iy+0)\n"
    "ld (ix+4),e\n"
    "add hl,de\n"
    "ld e,(iy+1)\n"
    "ld (ix+9),e\n"
    "add hl,de\n"
    "lea ix,ix+13\n"
    "lea iy,iy+2\n"
    "dec a\n"
    "jr nz,.Lk1_patch_pair\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"
);

/* Both encodings occupy two bytes. The long POP consumes three bytes and
   DEC SP rolls back the extra byte. The short POP consumes exactly two. */
static void set_weight_stream_mode(uint8_t *body, unsigned int cols, bool bank_local) {
    for (unsigned int i = 0; i < cols; i += 2, body += 13) {
        body[0] = bank_local ? 0x40 : 0xc1;
        body[1] = bank_local ? 0xc1 : 0x3b;
    }
}

/* JP's 3-byte address follows the opcode. Each pair of CB-prefixed
   instructions shifts one bit and occupies four bytes. */
static void patch_shift_jump(uint8_t *jump, const uint8_t *end, uint8_t shift_bits) {
    const uintptr_t target = (uintptr_t)end - 4u * shift_bits;
    memcpy(jump + 1, &target, sizeof(target));
}

static void k1_dense_layer(const volatile uint8_t * const *chunks, unsigned int chunk_rows,
                           unsigned int rows, unsigned int cols, uint8_t shift, unsigned int sum_u8,
                           const int *corrections, int16_t *out) {
    if (shift < 8 || shift > 16) {
        eclipse_fatal_error("K1 shift outside 8..16", shift);
        return;
    }
    const unsigned int base_bias = sum_u8 << 7;
    const unsigned int negative_base_bias = 0u - base_bias;
    uint8_t *acc_init = cols == 256 ? k1_acc_init_256 : k1_acc_init_64;
    memcpy(acc_init + 1, &negative_base_bias, sizeof(negative_base_bias));
    const unsigned int round_add = 1u << (shift - 1);
    const uint8_t shift_bits = (uint8_t)(shift - 8);
    if (cols == 256) {
        memcpy(k1_round_load_n256 + 1, &round_add, sizeof(round_add));
        memcpy(k1_round_load_p256 + 1, &round_add, sizeof(round_add));
        patch_shift_jump(k1_shift_jump_n256, k1_shift_end_n256, shift_bits);
        patch_shift_jump(k1_shift_jump_p256, k1_shift_end_p256, shift_bits);
    } else {
        memcpy(k1_round_load_n64 + 1, &round_add, sizeof(round_add));
        memcpy(k1_round_load_p64 + 1, &round_add, sizeof(round_add));
        patch_shift_jump(k1_shift_jump_n64, k1_shift_end_n64, shift_bits);
        patch_shift_jump(k1_shift_jump_p64, k1_shift_end_p64, shift_bits);
    }
    const unsigned int num_chunks = rows / chunk_rows;
    uint8_t *body = cols == 256 ? k1_smc_256_body : k1_smc_64_body;
    const unsigned int last_offset = chunk_rows * cols - 1;
    unsigned int out_idx = 0;
    for (unsigned int ch = 0; ch < num_chunks; ++ch, out_idx += chunk_rows) {
        const uint8_t *wchunk = (const uint8_t *)chunks[ch];
        const bool crosses_bank = ((uintptr_t)wchunk & 0xffffu) + last_offset > 0xffffu;
        if (crosses_bank) {
            set_weight_stream_mode(body, cols, false);
        }
        if (cols == 256) {
            k1_smc_chunk_256(wchunk, chunk_rows, corrections + out_idx, out + out_idx);
        } else {
            k1_smc_chunk_64(wchunk, chunk_rows, corrections + out_idx, out + out_idx);
        }
        if (crosses_bank) {
            set_weight_stream_mode(body, cols, true);
        }
    }
}

static void run_all_k1_layers(void) {
    /* Every layer uses the same activation prefix for its column width. */
    const unsigned int sum_256 = patch_smc(k1_smc_256_body, x_u8, 256 / 2);
    const unsigned int sum_64 = patch_smc(k1_smc_64_body, x_u8, 64 / 2);
    k1_dense_layer(gp_chunks, 128, 256, 256, shifts[0], sum_256, row_corrections + 0, outputs + 0);
    k1_dense_layer(&kp_ptr, 64, 64, 256, shifts[1], sum_256, row_corrections + 256, outputs + 256);
    k1_dense_layer(&op_ptr, 256, 256, 64, shifts[2], sum_64, row_corrections + 320, outputs + 320);
    k1_dense_layer(th_chunks, 128, 1024, 256, shifts[3], sum_256, row_corrections + 576, outputs + 576);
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
    for (unsigned int rep = 0; rep <= REPS; ++rep) {
        for (unsigned int r = 0; r < TOTAL_ROWS; ++r) {
            outputs[r] = ~expected_out[r];
        }
        start_32k_tick_timer_on_timer_2();
        run_all_k1_layers();
        uint32_t ticks = read_32k_tick_timer_on_timer_2();
        mism += count_mismatches();
        if (rep) {
            char key[] = "ticks00";
            key[5] += rep / 10;
            key[6] += rep % 10;
            eclipse_result_block_record(key, ticks);
            samples[rep - 1] = ticks;
        }
    }
    uint32_t hash = 2166136261UL;
    for (unsigned int i = 0; i < sizeof(outputs); ++i) {
        hash = (hash ^ ((const uint8_t *)outputs)[i]) * 16777619UL;
    }
    eclipse_result_block_record("output_hash", hash);
    sort_samples(samples);
    eclipse_result_block_record("k1_mism", mism);
    eclipse_result_block_record("k1_ticks", samples[REPS / 2]);
    eclipse_result_block_record("k1_min", samples[0]);
    eclipse_result_block_record("k1_max", samples[REPS - 1]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
