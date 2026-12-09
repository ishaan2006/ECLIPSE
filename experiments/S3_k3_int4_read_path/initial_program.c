/* S3-K3 Seed: Current stage3_model.h 4-bit weight read path (per-row string name lookup + per-row nibble/step unpack). */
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
/* RAM used by kernel state/buffers: 256 bytes (row_buf) */
static int8_t row_buf[WIDTH];
static const uint32_t kernel_ram_bytes = sizeof(row_buf);

static void setup_k3(void) {
}

static int read_weight_row_by_name(const char *matrix_name, uint16_t row, uint16_t columns,
                                   int8_t *codes_out, uint8_t *shift_out) {
    const MatrixDesc *m = NULL;
    for (unsigned int i = 0; i < NUM_MATRICES; ++i) {
        if (strcmp(matrix_dir[i].name, matrix_name) == 0) {
            m = &matrix_dir[i];
            break;
        }
    }
    if (!m || m->cols != columns) return -1;
    *shift_out = m->shift;
    const volatile uint8_t *nib = m->nibbles + (uint32_t)row * (columns / 2);
    const volatile uint8_t *stp = m->steps + (uint32_t)row * (columns / GROUP_SIZE);
    for (unsigned int g = 0; g < columns / GROUP_SIZE; ++g) {
        int step = (int)stp[g];
        const volatile uint8_t *gnib = nib + g * (GROUP_SIZE / 2);
        int8_t *out = codes_out + g * GROUP_SIZE;
        for (unsigned int i = 0; i < GROUP_SIZE / 2; ++i) {
            uint8_t byte_val = gnib[i];
            int8_t c0 = (int8_t)(byte_val & 15u);
            if (c0 >= 8) c0 -= 16;
            int8_t c1 = (int8_t)(byte_val >> 4);
            if (c1 >= 8) c1 -= 16;
            int v0 = c0 * step;
            if (v0 < -127) v0 = -127; else if (v0 > 127) v0 = 127;
            int v1 = c1 * step;
            if (v1 < -127) v1 = -127; else if (v1 > 127) v1 = 127;
            out[2 * i] = (int8_t)v0;
            out[2 * i + 1] = (int8_t)v1;
        }
    }
    return 0;
}

static void run_k3_layer(void) {
    for (unsigned int r = 0; r < WIDTH; ++r) {
        uint8_t s = 0;
        read_weight_row_by_name("sequence_mixers.0.gate_proj", (uint16_t)r, WIDTH, row_buf, &s);
        int32_t acc = 0;
        for (unsigned int c = 0; c < WIDTH; ++c) {
            acc += (int32_t)row_buf[c] * (int32_t)x_i8[c];
        }
        int32_t half = (int32_t)1L << (s - 1);
        int32_t mag = acc < 0 ? -acc : acc;
        int32_t rounded = (mag + half) >> s;
        int32_t val = acc < 0 ? -rounded : rounded;
        if (val < -32768L) val = -32768L;
        else if (val > 32767L) val = 32767L;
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
