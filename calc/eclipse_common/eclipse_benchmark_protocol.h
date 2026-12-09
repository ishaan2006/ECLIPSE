/* calc/eclipse_common/eclipse_benchmark_protocol.h
   Measurement protocol from manual section 9 (P1-T03). Every benchmark uses this one function.
   1. overhead: 31 empty start/read pairs, median.
   2. one untimed warm-up run of the kernel (fills the flash cache).
   3. 31 timed runs; each sample is raw minus the overhead median.
   4. report median, min and max of the samples (cycles at 48 MHz). */
#ifndef ECLIPSE_BENCHMARK_PROTOCOL_H
#define ECLIPSE_BENCHMARK_PROTOCOL_H
#include <stdbool.h>
#include <stdint.h>

#define ECLIPSE_BENCHMARK_REPETITIONS 31

typedef struct {
    uint32_t overhead_median_cycles;
    uint32_t median_cycles;
    uint32_t min_cycles;
    uint32_t max_cycles;
} eclipse_benchmark_statistics_t;

/* Set disable_interrupts_during_timed_region only when one kernel run is shorter than 100 ms. */
void eclipse_benchmark_measure_kernel_cycles(void (*kernel_under_test)(void),
                                             bool disable_interrupts_during_timed_region,
                                             eclipse_benchmark_statistics_t *statistics_out);

/* Writes <prefix>_med, _min, _max and _ovh (overhead) into the result block. prefix must be at most 11 characters. */
void eclipse_benchmark_record_statistics_in_result_block(const char *measurement_prefix_ascii,
                                                         const eclipse_benchmark_statistics_t *statistics);

#endif
