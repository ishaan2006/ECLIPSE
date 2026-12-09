/* calc/eclipse_common/eclipse_benchmark_protocol.c */
#include "eclipse_benchmark_protocol.h"
#include <string.h>
#include "eclipse_cycle_timer.h"
#include "eclipse_result_block.h"

static void sort_ascending_in_place(uint32_t *values, uint8_t count) {
    for (uint8_t outer = 1; outer < count; outer++) {
        uint32_t key = values[outer];
        uint8_t inner = outer;
        while (inner > 0 && values[inner - 1] > key) {
            values[inner] = values[inner - 1];
            inner--;
        }
        values[inner] = key;
    }
}

static uint32_t median_of_sorted(const uint32_t *sorted_values, uint8_t count) {
    return sorted_values[count / 2];
}

void eclipse_benchmark_measure_kernel_cycles(void (*kernel_under_test)(void),
                                             bool disable_interrupts_during_timed_region,
                                             eclipse_benchmark_statistics_t *statistics_out) {
    static uint32_t raw_samples[ECLIPSE_BENCHMARK_REPETITIONS];
    static uint32_t overhead_samples[ECLIPSE_BENCHMARK_REPETITIONS];

    for (uint8_t index = 0; index < ECLIPSE_BENCHMARK_REPETITIONS; index++) {
        start_cpu_cycle_counter_on_timer_2();
        overhead_samples[index] = read_cpu_cycle_counter_on_timer_2();
    }
    sort_ascending_in_place(overhead_samples, ECLIPSE_BENCHMARK_REPETITIONS);
    statistics_out->overhead_median_cycles = median_of_sorted(overhead_samples, ECLIPSE_BENCHMARK_REPETITIONS);

    kernel_under_test(); /* untimed warm-up */

    for (uint8_t index = 0; index < ECLIPSE_BENCHMARK_REPETITIONS; index++) {
        if (disable_interrupts_during_timed_region) {
            __asm__ volatile("di");
        }
        start_cpu_cycle_counter_on_timer_2();
        kernel_under_test();
        raw_samples[index] = read_cpu_cycle_counter_on_timer_2();
        if (disable_interrupts_during_timed_region) {
            __asm__ volatile("ei");
        }
    }

    for (uint8_t index = 0; index < ECLIPSE_BENCHMARK_REPETITIONS; index++) {
        raw_samples[index] -= statistics_out->overhead_median_cycles;
    }
    sort_ascending_in_place(raw_samples, ECLIPSE_BENCHMARK_REPETITIONS);
    statistics_out->min_cycles = raw_samples[0];
    statistics_out->median_cycles = median_of_sorted(raw_samples, ECLIPSE_BENCHMARK_REPETITIONS);
    statistics_out->max_cycles = raw_samples[ECLIPSE_BENCHMARK_REPETITIONS - 1];
}

void eclipse_benchmark_record_statistics_in_result_block(const char *measurement_prefix_ascii,
                                                         const eclipse_benchmark_statistics_t *statistics) {
    static const char *suffixes_ascii[4] = {"_med", "_min", "_max", "_ovh"};
    const uint32_t values_for_suffixes[4] = {statistics->median_cycles, statistics->min_cycles,
                                             statistics->max_cycles, statistics->overhead_median_cycles};
    for (uint8_t suffix_index = 0; suffix_index < 4; suffix_index++) {
        char measurement_name_ascii[16];
        if (strlen(measurement_prefix_ascii) + strlen(suffixes_ascii[suffix_index]) >= sizeof(measurement_name_ascii)) {
            eclipse_fatal_error("benchmark prefix too long", (uint32_t)strlen(measurement_prefix_ascii));
            return;
        }
        strcpy(measurement_name_ascii, measurement_prefix_ascii);
        strcat(measurement_name_ascii, suffixes_ascii[suffix_index]);
        eclipse_result_block_record(measurement_name_ascii, values_for_suffixes[suffix_index]);
    }
}
