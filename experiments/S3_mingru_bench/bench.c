/* Dedicated 256-column specialization of S3_k1_dense_kernel/best_opus_iter8.c. */
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"

#define MIXERS 5
#define WIDTH 256
#define HALF 128
#define REPS 31
#define ROWS (MIXERS * 2 * WIDTH)
static const volatile uint8_t *chunks[MIXERS][2][2];
static uint8_t x_u8[MIXERS][WIDTH], shifts[MIXERS][2];
static int16_t row_sums[ROWS], expected[ROWS], outputs[ROWS];

static unsigned crossing_chunks;

static bool load_all(void) {
    const volatile uint8_t *fixture;
    if (!find_archived_appvar_payload("MGIN", &fixture)) {
        eclipse_fatal_error("MGIN missing", 0);
        return false;
    }
    for (unsigned m = 0; m < MIXERS; ++m) {
        for (unsigned i = 0; i < WIDTH; ++i)
            x_u8[m][i] = fixture[m * WIDTH + i] ^ 128;
        for (unsigned p = 0; p < 2; ++p) {
            uint8_t shift = fixture[MIXERS * WIDTH + m * 2 + p];
            if (shift != 9 && shift != 10) {
                eclipse_fatal_error("Unexpected shift", shift);
                return false;
            }
#if ITERATION >= 5
            if (shift != FIXED_SHIFT) {
                eclipse_fatal_error("Fixed shift mismatch", shift);
                return false;
            }
#endif
            shifts[m][p] = shift;
            for (unsigned h = 0; h < 2; ++h) {
                char name[] = "MG0G0";
                name[2] += m;
                name[3] = p ? 'C' : 'G';
                name[4] += h;
                if (m == 0 && p == 0)
                    memcpy(name, "K1GP", 4);
                if (!find_archived_appvar_payload(name, &chunks[m][p][h])) {
                    eclipse_fatal_error("Weights missing", m * 4 + p * 2 + h);
                    return false;
                }
                uintptr_t offset = (uintptr_t)chunks[m][p][h] & 0xffffu;
                crossing_chunks += offset + HALF * WIDTH - 1 > 0xffffu;
            }
        }
    }
    fixture += MIXERS * (WIDTH + 2);
    for (unsigned r = 0; r < ROWS; ++r) {
        row_sums[r] = fixture[2*r] | ((uint16_t)fixture[2*r+1] << 8);
        expected[r] = fixture[2*(ROWS+r)] | ((uint16_t)fixture[2*(ROWS+r)+1] << 8);
    }
    return true;
}

/* Bank-local weights use POP.SIS BC (C=w0, B=w1). Crossing chunks use the long stack.
   13 code bytes per 2 MACs (6.5 B/MAC) vs 8 B/MAC. Interrupts off while SP is in flash.
   Row epilogue is fused: 2v = 2*acc - 2*base_bias - (rsum<<8)  (exact mod 2^24, |2v| < 2^23),
   then (2v + 2^s - (v < 0)) >> (s+1) via byte extract and 16-bit shifts.
   The positive path shifts logically in case rounding sets bit 23.
   The negative path shifts arithmetically and can round up to zero.
   |v| <= 2^22 and s >= 8 => |result| <= 16385, so no int16 clamp is needed. */
void k1_smc_chunk_256(const uint8_t *w, unsigned int rows, const int16_t *rsums, int16_t *out);
extern uint8_t k1_smc_256_body[];
extern uint8_t k1_acc_init_256[];
extern unsigned int k1_round_add;   /* 1 << shift */
#define K1_DECLARE_SHIFT_ASM(tag) \
    extern uint8_t k1_shift_jump_##tag[], k1_shift_end_##tag[]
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

#define ASM_STR_(n) #n
#define ASM_STR(n) ASM_STR_(n)
#if ITERATION >= 6
#define K1_LOAD_ROUND "ld de,1 << " ASM_STR(FIXED_SHIFT) "\n"
#else
#define K1_LOAD_ROUND "ld de,(_k1_round_add)\n"
#endif

#if ITERATION >= 5
/* The loader verifies the export shift for every projection. */
#define K1_ROUND_SHIFT_ASM(tag, high_shift) \
    K1_LOAD_ROUND                        \
    "add hl,de\n"                        \
    "ld (_k1_scratch),hl\n"              \
    "ld hl,(_k1_scratch+1)\n"            \
    ".rept " ASM_STR(FIXED_SHIFT) "-7\n" \
    high_shift " h\n"                    \
    "rr l\n"                             \
    ".endr\n"
#else
#define K1_ROUND_SHIFT_ASM(tag, high_shift) \
    "ld de,(_k1_round_add)\n"       \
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

#endif

/* All exported rows satisfy the host-checked signed 24-bit bound after
   rounding, so both signs can share the arithmetic right shift. */
#if ITERATION >= 7
#define K1_SIGNED_ROUND(tag) \
    "jp p,.Lk1_round_" tag "\n" \
    "dec hl\n"                   \
    ".Lk1_round_" tag ":\n"       \
    K1_ROUND_SHIFT_ASM(tag, "sra")
#else
#define K1_SIGNED_ROUND(tag) \
    "jp p,.Lk1_pos_" tag "\n"    \
    "dec hl\n"                   \
    K1_ROUND_SHIFT_ASM("n" tag, "sra") \
    "jr .Lk1_store_" tag "\n"    \
    ".Lk1_pos_" tag ":\n"        \
    K1_ROUND_SHIFT_ASM("p" tag, "srl") \
    ".Lk1_store_" tag ":\n"
#endif

#define K1_POP_EPILOGUE_ASM(tag) \
    "add hl,hl\n"                   \
    "ld de,(iy-1)\n"                \
    "ld e,0\n"                      \
    "or a,a\n"                      \
    "sbc hl,de\n"                   \
    "lea iy,iy+2\n"                 \
    K1_SIGNED_ROUND(tag) \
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
    ".globl _k1_round_add\n"
    "_k1_round_add:\n"
    ".byte 0,0,0\n"
    "_k1_scratch:\n"
    ".byte 0,0,0,0\n"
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
#if ITERATION < 8
static unsigned int patch_smc(uint8_t *body, const uint8_t *x, unsigned int count) {
    unsigned int sum = 0;
    uint8_t *p = body;
    for (unsigned int i = 0; i < count; i += 2, p += 13) {
        p[4] = x[i];
        p[9] = x[i + 1];
        sum += (unsigned int)x[i] + x[i + 1];
    }
    return sum;
}
#endif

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
#if ITERATION < 5
static void patch_shift_jump(uint8_t *jump, const uint8_t *end, uint8_t shift_bits) {
    const uintptr_t target = (uintptr_t)end - 4u * shift_bits;
    memcpy(jump + 1, &target, sizeof(target));
}
#endif

static void configure_projection(unsigned sum, uint8_t shift) {
    const unsigned bias = 0u - (sum << 7);
    memcpy(k1_acc_init_256 + 1, &bias, sizeof(bias));
#if ITERATION < 6
    k1_round_add = 1u << shift;
#else
    (void)shift;
#endif
#if ITERATION < 5
    patch_shift_jump(k1_shift_jump_n256, k1_shift_end_n256, shift - 7);
    patch_shift_jump(k1_shift_jump_p256, k1_shift_end_p256, shift - 7);
#endif
}

static void project_chunk(unsigned mixer, unsigned projection, unsigned half) {
    const uint8_t *w = (const uint8_t *)chunks[mixer][projection][half];
    unsigned start = (mixer * 2 + projection) * WIDTH + half * HALF;
#if ITERATION >= 4
    if (!crossing_chunks) {
        k1_smc_chunk_256(w, HALF, row_sums + start, outputs + start);
        return;
    }
#endif
    bool crosses = ((uintptr_t)w & 0xffffu) + HALF * WIDTH - 1 > 0xffffu;
    if (crosses)
        set_weight_stream_mode(k1_smc_256_body, WIDTH, false);
    k1_smc_chunk_256(w, HALF, row_sums + start, outputs + start);
    if (crosses)
        set_weight_stream_mode(k1_smc_256_body, WIDTH, true);
}

#if ITERATION >= 8
/* One short loop sums both bytes and patches the two MLT immediates. */
unsigned patch_activation_pair_loop(const uint8_t *x);
__asm__(
    ".pushsection .text.mg_patch,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _patch_activation_pair_loop\n"
    "_patch_activation_pair_loop:\n"
    "push ix\n"
    "push iy\n"
    "ld iy,0\n"
    "add iy,sp\n"
    "ld iy,(iy+9)\n"
    "ld ix,_k1_smc_256_body\n"
    "ld de,0\n"
    "ld hl,0\n"
    "ld a,128\n"
    ".Lmg_patch_pair:\n"
    "ld e,(iy+0)\n"
    "ld (ix+4),e\n"
    "add hl,de\n"
    "ld e,(iy+1)\n"
    "ld (ix+9),e\n"
    "add hl,de\n"
    "lea ix,ix+13\n"
    "lea iy,iy+2\n"
    "dec a\n"
    "jr nz,.Lmg_patch_pair\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"
);
#endif

static void run_projections(void) {
    for (unsigned m = 0; m < MIXERS; ++m) {
        unsigned sum;
#if ITERATION >= 8
        sum = patch_activation_pair_loop(x_u8[m]);
#elif ITERATION >= 1
        sum = patch_smc(k1_smc_256_body, x_u8[m], WIDTH);
#endif
#if ITERATION == 3
        configure_projection(sum, shifts[m][0]);
        for (unsigned h = 0; h < 2; ++h) {
            if (h && shifts[m][0] != shifts[m][1])
                configure_projection(sum, shifts[m][0]);
            project_chunk(m, 0, h);
            if (shifts[m][0] != shifts[m][1])
                configure_projection(sum, shifts[m][1]);
            project_chunk(m, 1, h);
        }
#else
        for (unsigned p = 0; p < 2; ++p) {
#if ITERATION == 0
            sum = patch_smc(k1_smc_256_body, x_u8[m], WIDTH);
#endif
#if ITERATION >= 5
            if (!p)
#elif ITERATION >= 2
            if (!p || shifts[m][0] != shifts[m][1])
#endif
                configure_projection(sum, shifts[m][p]);
            for (unsigned h = 0; h < 2; ++h)
                project_chunk(m, p, h);
        }
#endif
    }
}

int main(void) {
    eclipse_result_block_begin();
    if (!load_all())
        return 1;
    uint32_t mismatches = 0, first = UINT32_MAX;
    for (unsigned rep = 0; rep <= REPS; ++rep) {
        /* Poison every slot each pass so a skipped write cannot match stale output. */
        for (unsigned r = 0; r < ROWS; ++r)
            outputs[r] = ~expected[r];
        start_32k_tick_timer_on_timer_2();
        run_projections();
        uint32_t ticks = read_32k_tick_timer_on_timer_2();
        for (unsigned r = 0; r < ROWS; ++r) {
            if (outputs[r] != expected[r]) {
                if (!mismatches) first = r;
                ++mismatches;
            }
        }
        if (rep) {
            char key[] = "ticks00";
            key[5] += rep / 10;
            key[6] += rep % 10;
            eclipse_result_block_record(key, ticks);
        }
    }
    uint32_t hash = 2166136261UL;
    for (unsigned i = 0; i < sizeof(outputs); ++i)
        hash = (hash ^ ((uint8_t *)outputs)[i]) * 16777619UL;
    eclipse_result_block_record("crossing_chunks", crossing_chunks);
    eclipse_result_block_record("outputs", ROWS);
    eclipse_result_block_record("mismatches", mismatches);
    eclipse_result_block_record("first_mismatch", first);
    eclipse_result_block_record("output_hash", hash);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
