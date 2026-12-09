/* calc/bench_nop_loop_1000/src/main.c
   P1-T03 acceptance kernel: 1000 NOP instructions in a C loop, measured with the shared protocol. */
#include <stdbool.h>
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"

static void kernel_nop_loop_1000(void) {
    for (unsigned int iteration_index = 0; iteration_index < 1000; iteration_index++) {
        __asm__ volatile("nop");
    }
}

int main(void) {
    eclipse_benchmark_statistics_t statistics;
    eclipse_result_block_begin();
    eclipse_benchmark_measure_kernel_cycles(kernel_nop_loop_1000, true, &statistics);
    eclipse_benchmark_record_statistics_in_result_block("nop1000", &statistics);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
