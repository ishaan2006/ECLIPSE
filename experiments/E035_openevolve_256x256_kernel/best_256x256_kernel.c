/* E035 / Stage 3 256x256 ternary matrix-vector multiply kernel (agy iteration 4). */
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
enum { SPARSE_TERMS = 32 };

struct sparse_row {
    int initial_sum;
    const uint8_t *terms[SPARSE_TERMS];
};

_Static_assert(WIDTH == 256 && SPARSE_TERMS == 32 && sizeof(int32_t) == 4,
               "sparse assembly dimensions");
_Static_assert(128L * SPARSE_TERMS <= INT16_MAX, "sparse output fits in signed 16 bits");
_Static_assert(__builtin_offsetof(struct sparse_row, terms) == 3 &&
               sizeof(struct sparse_row) == 99, "sparse assembly row layout");

static struct sparse_row sparse_rows[WIDTH];
static uint8_t sparse_values[2 * WIDTH + 1];
static bool sparse_ready;

static void setup_kernel_weights(void) {
    sparse_ready = false;
    for (unsigned int row = 0; row < WIDTH; ++row) {
        const volatile uint8_t *weights = weight_payload[row >> 7] + (row & 127u) * WIDTH;
        struct sparse_row *packed = &sparse_rows[row];
        unsigned int count = 0;
        int initial_sum = 0;
        for (unsigned int col = 0; col < WIDTH; ++col) {
            uint8_t weight = weights[col];
            if (weight == 128) {
                continue;
            }
            if (count == SPARSE_TERMS) {
                return;
            }
            bool positive = weight == 129;
            packed->terms[count++] = sparse_values + (positive ? 0 : WIDTH) + col;
            initial_sum -= positive ? 128 : 127;
        }
        while (count < SPARSE_TERMS) {
            packed->terms[count++] = sparse_values + 2 * WIDTH;
        }
        packed->initial_sum = initial_sum;
    }
    sparse_ready = true;
}

void e035_sparse_matvec(const struct sparse_row *rows, int32_t *out,
                        const int8_t *input, uint8_t *values);

__asm__(
    ".pushsection .text.e035_sparse_matvec,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _e035_sparse_matvec\n"
    "_e035_sparse_matvec:\n"
    "push ix\n"
    "ld ix,0\n"
    "add ix,sp\n"
    "di\n"
    "push iy\n"
    "ld de,(ix+15)\n"
    "ld hl,256\n"
    "add hl,de\n"
    "push hl\n"
    "pop bc\n"
    "ld hl,(ix+12)\n"
    "ld iyl,64\n"
    ".Le035_values:\n"
    ".rept 4\n"
    "ld a,(hl)\n"
    "xor 128\n"
    "ld (de),a\n"
    "cpl\n"
    "ld (bc),a\n"
    "inc hl\n"
    "inc de\n"
    "inc bc\n"
    ".endr\n"
    "dec iyl\n"
    "jp nz,.Le035_values\n"
    /* Save SP, set IX = out, SP = rows, IYL = 0 (256 rows) */
    "ld hl,0\n"
    "add hl,sp\n"
    "ld (.Le035_saved_sp),hl\n"
    "ld hl,(ix+9)\n"
    "ld de,(ix+6)\n"
    "push hl\n"
    "pop ix\n"
    "ex de,hl\n"
    "ld sp,hl\n"
    "xor a\n"
    "ld iyl,a\n"
    "ld de,0\n"
    ".Le035_row:\n"
    "pop hl\n"
    ".rept 32\n"
    "pop bc\n"
    "ld a,(bc)\n"
    "ld e,a\n"
    "add hl,de\n"
    ".endr\n"
    "ld (ix+0),hl\n"
    "ld a,h\n"
    "add a,a\n"
    "sbc a,a\n"
    "ld (ix+3),a\n"
    "lea ix,ix+4\n"
    "dec iyl\n"
    "jp nz,.Le035_row\n"
    "ld hl,(.Le035_saved_sp)\n"
    "ld sp,hl\n"
    "pop iy\n"
    "ei\n"
    "pop ix\n"
    "ret\n"
    ".section .bss.e035_saved_sp,\"aw\",@nobits\n"
    ".Le035_saved_sp:\n"
    ".zero 3\n"
    ".popsection\n"
);

static void run_kernel(void) {
    if (sparse_ready) {
        e035_sparse_matvec(sparse_rows, outputs, activations, sparse_values);
        sink = outputs[0];
        return;
    }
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
