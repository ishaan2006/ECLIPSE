/* calc/bench_microbenchmarks/src/main.c
   E002 instruction and small-kernel costs (P1-T04.1). Each kernel runs 1000 iterations of its operation.
   Every accumulator is stored to a volatile sink each iteration, so clang cannot fold the loop into a closed form
   (an empty asm did not stop it: obj/lto.s showed add8 folded to a constant). The "+r" asm constraint crashes the
   eZ80 backend (G_ANYEXT legalization), so it is not used.
   The host subtracts the "loop1000" baseline to get the per-operation cost. Cycles are medians of 31 runs. */
#include <stdbool.h>
#include <stdint.h>
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"

#define KERNEL_ITERATIONS 1000

static volatile uint32_t measurement_sink;

static void kernel_loop_only(void) {
    unsigned int iteration_index = 0;
    for (unsigned int loop_count = 0; loop_count < KERNEL_ITERATIONS; loop_count++) {
        iteration_index++;
        measurement_sink = iteration_index;
    }
    measurement_sink = iteration_index;
}

static void kernel_add_uint8(void) {
    uint8_t accumulator = 0;
    for (unsigned int iteration_index = 0; iteration_index < KERNEL_ITERATIONS; iteration_index++) {
        accumulator = (uint8_t)(accumulator + (uint8_t)iteration_index);
        measurement_sink = (uint32_t)accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_add_uint24(void) {
    unsigned int accumulator = 0;
    for (unsigned int iteration_index = 0; iteration_index < KERNEL_ITERATIONS; iteration_index++) {
        accumulator += iteration_index;
        measurement_sink = (uint32_t)accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_add_uint32(void) {
    uint32_t accumulator = 0;
    for (uint32_t iteration_index = 0; iteration_index < KERNEL_ITERATIONS; iteration_index++) {
        accumulator += iteration_index;
        measurement_sink = (uint32_t)accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_multiply_uint8_to_uint16(void) {
    uint16_t accumulator = 0;
    const uint8_t multiplier = 0x5B; /* local constant: no memory read inside the timed loop */
    for (unsigned int iteration_index = 0; iteration_index < KERNEL_ITERATIONS; iteration_index++) {
        accumulator = (uint16_t)(accumulator + (uint16_t)((uint8_t)iteration_index * multiplier));
        measurement_sink = (uint32_t)accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_shift_right_uint8(void) {
    uint8_t value = 0xA5;
    for (unsigned int iteration_index = 0; iteration_index < KERNEL_ITERATIONS; iteration_index++) {
        value = (uint8_t)((value >> 1) ^ (uint8_t)iteration_index);
        measurement_sink = (uint32_t)value;
    }
    measurement_sink = value;
}

static __attribute__((noinline)) unsigned int callee_increment(unsigned int value) {
    return value + 1;
}

static void kernel_call_noinline(void) {
    unsigned int value = 0;
    for (unsigned int iteration_index = 0; iteration_index < KERNEL_ITERATIONS; iteration_index++) {
        value = callee_increment(value);
        measurement_sink = (uint32_t)value;
    }
    measurement_sink = value;
}

static void measure_one_kernel_and_record(void (*kernel_under_test)(void), const char *measurement_prefix_ascii) {
    eclipse_benchmark_statistics_t statistics;
    eclipse_benchmark_measure_kernel_cycles(kernel_under_test, true, &statistics);
    eclipse_benchmark_record_statistics_in_result_block(measurement_prefix_ascii, &statistics);
}

int main(void) {
    eclipse_result_block_begin();
    measure_one_kernel_and_record(kernel_loop_only, "loop1000");
    measure_one_kernel_and_record(kernel_add_uint8, "add8_1000");
    measure_one_kernel_and_record(kernel_add_uint24, "add24_1000");
    measure_one_kernel_and_record(kernel_add_uint32, "add32_1000");
    measure_one_kernel_and_record(kernel_multiply_uint8_to_uint16, "mul8_1000");
    measure_one_kernel_and_record(kernel_shift_right_uint8, "shr8_1000");
    measure_one_kernel_and_record(kernel_call_noinline, "call1000");
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
