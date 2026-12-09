/* S3-K3 Iter 2: Find matrix once + unpack whole 256x256 layer to RAM once in setup + K1 SMC 256x MLT. RAM: 66,944 bytes. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define WIDTH 256
#define GROUP_SIZE 32
#define GROUPS_PER_ROW (WIDTH / GROUP_SIZE)
#define NUM_MATRICES 40
#define REPS 5

static const volatile uint8_t *k3w4_ptr;
static const volatile uint8_t *k3in_ptr;
static int8_t x_i8[WIDTH];
static uint8_t shift_val;
static int16_t expected_out[WIDTH];
static int16_t outputs[WIDTH];
static uint32_t samples[REPS];
static volatile int16_t sink;

typedef struct {
    const char *name;
    const volatile uint8_t *nibbles;
    const volatile uint8_t *steps;
    uint16_t cols;
    uint8_t shift;
} MatrixDesc;

static MatrixDesc matrix_dir[NUM_MATRICES];

static int16_t read_i16(const volatile uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static void init_matrix_dir(void) {
    static const char *const names[NUM_MATRICES] = {
        "sequence_mixers.0.cand_proj", "sequence_mixers.1.gate_proj", "sequence_mixers.1.cand_proj",
        "sequence_mixers.2.gate_proj", "sequence_mixers.2.cand_proj", "sequence_mixers.3.q_proj",
        "sequence_mixers.3.k_proj", "sequence_mixers.3.v_proj", "sequence_mixers.3.o_proj",
        "sequence_mixers.4.gate_proj", "sequence_mixers.4.cand_proj", "sequence_mixers.5.gate_proj",
        "sequence_mixers.5.cand_proj", "mlps.0.router", "mlps.0.up.0", "mlps.0.down.0",
        "mlps.0.up.1", "mlps.0.down.1", "mlps.0.up.2", "mlps.0.down.2",
        "mlps.0.up.3", "mlps.0.down.3", "mlps.1.router", "mlps.1.up.0",
        "mlps.1.down.0", "mlps.1.up.1", "mlps.1.down.1", "mlps.2.router",
        "mlps.2.up.0", "mlps.2.down.0", "mlps.3.router", "mlps.3.up.0",
        "mlps.3.down.0", "mlps.4.router", "mlps.4.up.0", "mlps.4.down.0",
        "mlps.5.router", "class_head", "token_head", "sequence_mixers.0.gate_proj"
    };
    for (unsigned int i = 0; i < NUM_MATRICES; ++i) {
        matrix_dir[i].name = names[i];
        matrix_dir[i].nibbles = k3w4_ptr;
        matrix_dir[i].steps = k3w4_ptr + (WIDTH * WIDTH) / 2;
        matrix_dir[i].cols = WIDTH;
        matrix_dir[i].shift = shift_val;
    }
}

// EVOLVE-BLOCK-START
static uint8_t layer_u8[WIDTH * WIDTH];
static int16_t layer_rsums[WIDTH];
static uint8_t nibble_u8_lut[20][16];
static int8_t nibble_i8_lut[20][16];
static uint8_t unpacked_shift;
static const uint32_t kernel_ram_bytes =
    sizeof(layer_u8) + sizeof(layer_rsums) + sizeof(nibble_u8_lut) + sizeof(nibble_i8_lut);

unsigned int k3_smc_256(const uint8_t *w);
extern uint8_t k3_smc_256_body[];

__asm__(
    ".pushsection .text.k3_smc_256,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _k3_smc_256\n"
    ".globl _k3_smc_256_body\n"
    "_k3_smc_256:\n"
    "pop bc\n"
    "pop de\n"
    "push de\n"
    "push bc\n"
    "ld hl,0\n"
    "_k3_smc_256_body:\n"
    ".rept 256\n"
    "ld a,(de)\n"
    "inc de\n"
    "ld b,a\n"
    "ld c,0\n"
    "mlt bc\n"
    "add hl,bc\n"
    ".endr\n"
    "ret\n"
    ".popsection\n"
);

static const MatrixDesc *find_matrix_once(const char *matrix_name) {
    for (unsigned int i = 0; i < NUM_MATRICES; ++i) {
        if (strcmp(matrix_dir[i].name, matrix_name) == 0) return &matrix_dir[i];
    }
    return NULL;
}

static void setup_k3(void) {
    for (int step = 0; step < 20; ++step) {
        for (int nib = 0; nib < 16; ++nib) {
            int code = nib >= 8 ? nib - 16 : nib;
            int v = code * step;
            if (v < -127) v = -127;
            else if (v > 127) v = 127;
            nibble_i8_lut[step][nib] = (int8_t)v;
            nibble_u8_lut[step][nib] = (uint8_t)(v + 128);
        }
    }
    const MatrixDesc *m = find_matrix_once("sequence_mixers.0.gate_proj");
    unpacked_shift = m->shift;
    uint8_t *out = layer_u8;
    for (unsigned int r = 0; r < WIDTH; ++r) {
        const volatile uint8_t *gnib = m->nibbles + (uint32_t)r * (WIDTH / 2);
        const volatile uint8_t *stp = m->steps + (uint32_t)r * GROUPS_PER_ROW;
        int rsum = 0;
        for (unsigned int g = 0; g < GROUPS_PER_ROW; ++g) {
            uint8_t step = stp[g];
            const uint8_t *lu = nibble_u8_lut[step];
            const int8_t *li = nibble_i8_lut[step];
            for (unsigned int i = 0; i < GROUP_SIZE / 2; ++i) {
                uint8_t bv = gnib[i];
                uint8_t lo = bv & 15u;
                uint8_t hi = bv >> 4;
                out[0] = lu[lo];
                out[1] = lu[hi];
                rsum += li[lo] + li[hi];
                out += 2;
            }
            gnib += GROUP_SIZE / 2;
        }
        layer_rsums[r] = (int16_t)rsum;
    }
}

static void run_k3_layer(void) {
    int sum_x = 0;
    uint8_t *p = k3_smc_256_body + 4;
    for (unsigned int c = 0; c < WIDTH; ++c, p += 8) {
        sum_x += x_i8[c];
        *p = (uint8_t)((int)x_i8[c] + 128);
    }
    const int base_bias = (sum_x << 7) + ((int)WIDTH << 14);
    const uint8_t s = unpacked_shift;
    const int half = 1 << (s - 1);
    const uint8_t *wrow = layer_u8;
    for (unsigned int r = 0; r < WIDTH; ++r, wrow += WIDTH) {
        unsigned int prod = k3_smc_256(wrow);
        int acc = (int)prod - ((int)layer_rsums[r] << 7) - base_bias;
        int mag = acc < 0 ? -acc : acc;
        int rounded = (mag + half) >> s;
        int val = acc < 0 ? -rounded : rounded;
        if (val < -32768) val = -32768;
        else if (val > 32767) val = 32767;
        outputs[r] = (int16_t)val;
    }
    sink = outputs[0];
}
// EVOLVE-BLOCK-END

static uint32_t count_mismatches(void) {
    uint32_t mism = 0;
    for (unsigned int r = 0; r < WIDTH; ++r) {
        if (outputs[r] != expected_out[r]) ++mism;
    }
    return mism;
}

static void sort_samples(uint32_t *values) {
    for (unsigned int i = 1; i < REPS; ++i) {
        uint32_t v = values[i];
        unsigned int j = i;
        while (j > 0 && values[j - 1] > v) { values[j] = values[j - 1]; --j; }
        values[j] = v;
    }
}

int main(void) {
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload("K3W4", &k3w4_ptr) ||
        !find_archived_appvar_payload("K3IN", &k3in_ptr)) {
        eclipse_fatal_error("K3 AppVar missing", 0);
        return 1;
    }
    for (unsigned int i = 0; i < WIDTH; ++i) x_i8[i] = (int8_t)k3in_ptr[i];
    shift_val = k3in_ptr[WIDTH];
    for (unsigned int r = 0; r < WIDTH; ++r) expected_out[r] = read_i16(k3in_ptr + WIDTH + 1 + r * 2);
    init_matrix_dir();
    setup_k3();

    uint32_t mism = 0;
    run_k3_layer();
    mism += count_mismatches();
    for (unsigned int rep = 0; rep < REPS; ++rep) {
        start_32k_tick_timer_on_timer_2();
        run_k3_layer();
        samples[rep] = read_32k_tick_timer_on_timer_2();
        if (count_mismatches()) mism += 1;
    }
    sort_samples(samples);
    eclipse_result_block_record("k3_mism", mism);
    eclipse_result_block_record("k3_ticks", samples[REPS / 2]);
    eclipse_result_block_record("k3_min", samples[0]);
    eclipse_result_block_record("k3_max", samples[REPS - 1]);
    eclipse_result_block_record("k3_ram", kernel_ram_bytes);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
