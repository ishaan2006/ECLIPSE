/* S3-K1 Iteration 6: (ix+d) indexed weight load (-128..+127) eliminating per-MAC pointer increment + fused epilogue. */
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
void k1_ix_fused_64(const uint8_t *w, unsigned int rows, const int16_t *rsums, int16_t *out);
void k1_ix_fused_256(const uint8_t *w_plus_128, unsigned int rows, const int16_t *rsums, int16_t *out);
extern uint8_t k1_ix_f64_body[];
extern uint8_t k1_ix_f256_body[];

int k1_base_bias6;
int k1_half6;
uint8_t k1_shift6;
uint8_t k1_shift_tmp6[4] = {0, 0, 0, 0};
const int16_t *k1_rsum_ptr6;

__asm__(
    ".pushsection .text.k1_ix_fused,\"ax\",@progbits\n"
    ".assume adl=1\n"

    /* Common epilogue: HL = sum(u8*u8), IY = &out[r]. Uses k1_rsum_ptr6. Preserves IX! */
    ".Lk1_ix_epilogue:\n"
    "push de\n"
    "ex de,hl\n"       /* DE = acc */
    "ld hl,(_k1_rsum_ptr6)\n"
    "ld c,(hl)\n"
    "inc hl\n"
    "ld b,(hl)\n"
    "inc hl\n"
    "ld (_k1_rsum_ptr6),hl\n"
    "push de\n"        /* save acc */
    /* Sign-extend 16-bit BC -> 24-bit HL */
    "ld a,b\n"
    "add a,a\n"
    "sbc a,a\n"
    "ld hl,0\n"
    "ld l,c\n"
    "ld h,b\n"
    "or a,a\n"
    "jr z,.Lix_rpos\n"
    "ld bc,-65536\n"
    "add hl,bc\n"
    ".Lix_rpos:\n"
    "add hl,hl\n"
    "add hl,hl\n"
    "add hl,hl\n"
    "add hl,hl\n"
    "add hl,hl\n"
    "add hl,hl\n"
    "add hl,hl\n"      /* HL = rsum << 7 */
    "ld bc,(_k1_base_bias6)\n"
    "add hl,bc\n"
    "ex de,hl\n"       /* DE = bias_total */
    "pop hl\n"         /* HL = acc */
    "or a,a\n"
    "sbc hl,de\n"      /* HL = signed acc */
    "ld c,0\n"
    "push hl\n"
    "ld de,0\n"
    "ex de,hl\n"
    "or a,a\n"
    "sbc hl,de\n"      /* HL = -acc */
    "jp m,.Lix_apos\n"
    "jr z,.Lix_azero\n"
    "ld c,1\n"
    "pop de\n"
    "jr .Lix_mag\n"
    ".Lix_azero:\n"
    "pop de\n"
    "ld hl,0\n"
    "jr .Lix_store\n"
    ".Lix_apos:\n"
    "pop hl\n"
    ".Lix_mag:\n"
    "ld de,(_k1_half6)\n"
    "add hl,de\n"
    "ld a,(_k1_shift6)\n"
    "sub a,8\n"
    "ld b,a\n"
    "ld (_k1_shift_tmp6),hl\n"
    "ld hl,(_k1_shift_tmp6+1)\n"
    "or a,a\n"
    "jr z,.Lix_shr_done\n"
    ".Lix_shr:\n"
    "srl h\n"
    "rr l\n"
    "djnz .Lix_shr\n"
    ".Lix_shr_done:\n"
    "bit 0,c\n"
    "jr nz,.Lix_neg\n"
    "ld de,32768\n"
    "or a,a\n"
    "sbc hl,de\n"
    "jr c,.Lix_pok\n"
    "ld hl,32767\n"
    "jr .Lix_store\n"
    ".Lix_pok:\n"
    "add hl,de\n"
    "jr .Lix_store\n"
    ".Lix_neg:\n"
    "ld de,32769\n"
    "or a,a\n"
    "sbc hl,de\n"
    "jr c,.Lix_nok\n"
    "ld hl,-32768\n"
    "jr .Lix_store\n"
    ".Lix_nok:\n"
    "add hl,de\n"
    "ex de,hl\n"
    "ld hl,0\n"
    "or a,a\n"
    "sbc hl,de\n"
    ".Lix_store:\n"
    "ld (iy+0),l\n"
    "ld (iy+1),h\n"
    "lea iy,iy+2\n"
    "pop de\n"
    "ret\n"

    ".globl _k1_ix_fused_64\n"
    ".globl _k1_ix_f64_body\n"
    "_k1_ix_fused_64:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld hl,(ix+15)\n"  /* rsums */
    "ld (_k1_rsum_ptr6),hl\n"
    "ld iy,(ix+18)\n"  /* out */
    "ld a,(ix+12)\n"   /* rows */
    "ld ix,(ix+9)\n"   /* w */
    "ld de,64\n"
    ".Lk1_ix64_row:\n"
    "ex af,af'\n"
    "ld hl,0\n"
    "_k1_ix_f64_body:\n"
    ".irp idx,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63\n"
    "ld b,(ix+\\idx)\n"
    "ld c,0\n"
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "add ix,de\n"
    "call .Lk1_ix_epilogue\n"
    "ex af,af'\n"
    "dec a\n"
    "jp nz,.Lk1_ix64_row\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"

    ".globl _k1_ix_fused_256\n"
    ".globl _k1_ix_f256_body\n"
    "_k1_ix_fused_256:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "ld hl,(ix+15)\n"  /* rsums */
    "ld (_k1_rsum_ptr6),hl\n"
    "ld iy,(ix+18)\n"  /* out */
    "ld a,(ix+12)\n"   /* rows */
    "ld ix,(ix+9)\n"   /* w + 128 */
    "ld de,256\n"
    ".Lk1_ix256_row:\n"
    "ex af,af'\n"
    "ld hl,0\n"
    "_k1_ix_f256_body:\n"
    ".irp off,-128,-127,-126,-125,-124,-123,-122,-121,-120,-119,-118,-117,-116,-115,-114,-113,-112,-111,-110,-109,-108,-107,-106,-105,-104,-103,-102,-101,-100,-99,-98,-97,-96,-95,-94,-93,-92,-91,-90,-89,-88,-87,-86,-85,-84,-83,-82,-81,-80,-79,-78,-77,-76,-75,-74,-73,-72,-71,-70,-69,-68,-67,-66,-65,-64,-63,-62,-61,-60,-59,-58,-57,-56,-55,-54,-53,-52,-51,-50,-49,-48,-47,-46,-45,-44,-43,-42,-41,-40,-39,-38,-37,-36,-35,-34,-33,-32,-31,-30,-29,-28,-27,-26,-25,-24,-23,-22,-21,-20,-19,-18,-17,-16,-15,-14,-13,-12,-11,-10,-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127\n"
    "ld b,(ix+\\off)\n"
    "ld c,0\n"
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "add ix,de\n"
    "call .Lk1_ix_epilogue\n"
    "ex af,af'\n"
    "dec a\n"
    "jp nz,.Lk1_ix256_row\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"
);

static void patch_smc6(uint8_t *body, const uint8_t *x, unsigned int count) {
    /* ld b,(ix+d) is 3 bytes (DD 46 dd); ld c,imm is 2 bytes (0E imm), so imm is at +4 */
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
        patch_smc6(k1_ix_f256_body, x_u8, 256);
    } else {
        patch_smc6(k1_ix_f64_body, x_u8, 64);
    }
    k1_base_bias6 = (sum_x << 7) + ((int)cols << 14);
    k1_half6 = 1 << (shift - 1);
    k1_shift6 = shift;
    const unsigned int num_chunks = rows / chunk_rows;
    unsigned int out_idx = 0;
    for (unsigned int ch = 0; ch < num_chunks; ++ch) {
        const uint8_t *wchunk = (const uint8_t *)chunks[ch];
        if (cols == 256) {
            k1_ix_fused_256(wchunk + 128, chunk_rows, rsums + out_idx, out + out_idx);
        } else {
            k1_ix_fused_64(wchunk, chunk_rows, rsums + out_idx, out + out_idx);
        }
        out_idx += chunk_rows;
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
