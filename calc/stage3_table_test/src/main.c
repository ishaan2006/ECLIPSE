/* S3TAB: CEmu bit-exact check for E034 shift requantization and activation LUTs. */
#include <stdint.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "generated_stage3_tables.h"

static int32_t requantize_signed24(int32_t value, uint8_t shift) {
    if (shift == 0) return value;
    uint32_t magnitude = value < 0 ? (uint32_t)(-value) : (uint32_t)value;
    uint32_t rounded = (magnitude + (1u << (shift - 1))) >> shift;
    return value < 0 ? -(int32_t)rounded : (int32_t)rounded;
}

static uint32_t bench_baseline(const int32_t *values, unsigned int repeats) {
    volatile int32_t sink = 0;
    for (unsigned int r = 0; r < repeats; ++r) {
        for (unsigned int i = 0; i < 256; ++i) {
            long scaled = ((long)values[i] * 128L + 128L) >> 8;
            if (scaled < 0) scaled = 0; else if (scaled > 255) scaled = 255;
            sink += (int32_t)scaled;
        }
    }
    return (uint32_t)sink;
}

static uint32_t bench_shift(const int32_t *values, unsigned int repeats) {
    volatile int32_t sink = 0;
    for (unsigned int r = 0; r < repeats; ++r) {
        for (unsigned int i = 0; i < 256; ++i) {
            int32_t scaled = requantize_signed24(values[i], 1);
            if (scaled < 0) scaled = 0; else if (scaled > 255) scaled = 255;
            sink += scaled;
        }
    }
    return (uint32_t)sink;
}

static void sort31(uint32_t *values) {
    for (unsigned int i = 1; i < 31; ++i) {
        uint32_t value = values[i];
        unsigned int j = i;
        while (j > 0 && values[j - 1] > value) { values[j] = values[j - 1]; --j; }
        values[j] = value;
    }
}

int main(void) {
    int32_t benchmark_values[256];
    for (unsigned int i = 0; i < 256; ++i) benchmark_values[i] = (int32_t)((i * 65537u) & 0x00FFFFFFu) - 0x007FFFFF;
    uint32_t output_mismatches = 0;
    for (unsigned int i = 0; i < 256; ++i) {
        long baseline_value = ((long)benchmark_values[i] * 128L + 128L) >> 8;
        int32_t shift_value = requantize_signed24(benchmark_values[i], 1);
        if ((baseline_value < 0 ? 0 : baseline_value > 255 ? 255 : baseline_value) !=
            (shift_value < 0 ? 0 : shift_value > 255 ? 255 : shift_value)) ++output_mismatches;
    }
    uint32_t baseline_samples[31], shift_samples[31];
    for (unsigned int sample = 0; sample < 31; ++sample) {
        start_cpu_cycle_counter_on_timer_2();
        uint32_t baseline_sink = bench_baseline(benchmark_values, 8);
        uint32_t baseline_cycles = read_cpu_cycle_counter_on_timer_2();
        start_cpu_cycle_counter_on_timer_2();
        uint32_t shift_sink = bench_shift(benchmark_values, 8);
        uint32_t shift_cycles = read_cpu_cycle_counter_on_timer_2();
        baseline_samples[sample] = baseline_cycles;
        shift_samples[sample] = shift_cycles;
        if (baseline_sink != shift_sink) ++output_mismatches;
    }
    sort31(baseline_samples);
    sort31(shift_samples);
    uint32_t shift_mismatches = 0;
    for (unsigned int i = 0; i < sizeof(shift_vectors) / sizeof(shift_vectors[0]); ++i) {
        const shift_vector_t *v = &shift_vectors[i];
        if (requantize_signed24(v->value, v->shift) != v->expected) ++shift_mismatches;
    }
    uint32_t hashes[3] = {0x811C9DC5u, 0x811C9DC5u, 0x811C9DC5u};
    for (unsigned int i = 0; i < 256; ++i) {
        int8_t signed_input = (int8_t)((int)i - 128);
        uint8_t index = (uint8_t)((int)signed_input + 128);
        hashes[0] = (hashes[0] ^ RELU_SQUARED_U8[index]) * 0x01000193u;
        hashes[1] = (hashes[1] ^ SIGMOID_U8[index]) * 0x01000193u;
        hashes[2] = (hashes[2] ^ EXP_U8[index]) * 0x01000193u;
    }
    uint32_t relu_mismatches = hashes[0] != RELU_SQUARED_U8_FNV1A32;
    uint32_t sigmoid_mismatches = hashes[1] != SIGMOID_U8_FNV1A32;
    uint32_t exp_mismatches = hashes[2] != EXP_U8_FNV1A32;
    eclipse_result_block_begin();
    eclipse_result_block_record("shift_mism", shift_mismatches);
    eclipse_result_block_record("out_mismatch", output_mismatches);
    eclipse_result_block_record("base_med", baseline_samples[15]);
    eclipse_result_block_record("shift_med", shift_samples[15]);
    eclipse_result_block_record("base_min", baseline_samples[0]);
    eclipse_result_block_record("shift_min", shift_samples[0]);
    eclipse_result_block_record("base_max", baseline_samples[30]);
    eclipse_result_block_record("shift_max", shift_samples[30]);
    eclipse_result_block_record("relu_mism", relu_mismatches);
    eclipse_result_block_record("sigm_mism", sigmoid_mismatches);
    eclipse_result_block_record("exp_mism", exp_mismatches);
    eclipse_result_block_record("shift_vecs", sizeof(shift_vectors) / sizeof(shift_vectors[0]));
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
