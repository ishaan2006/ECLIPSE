/* Host-only stand-in for eclipse_result_block.c so the evaluator can run the
   311 golden vectors with clang on the Mac. Exit code 0 only when
   calc_mism == 0 and calc_count == 311. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "eclipse_result_block.h"

static long host_calc_mismatch_count = -1;
static long host_calc_vector_count = -1;

void eclipse_result_block_begin(void) {}

void eclipse_result_block_record(const char *measurement_name_ascii, uint32_t measured_value) {
    if (strcmp(measurement_name_ascii, "calc_mism") == 0) host_calc_mismatch_count = (long)measured_value;
    if (strcmp(measurement_name_ascii, "calc_count") == 0) host_calc_vector_count = (long)measured_value;
}

void eclipse_result_block_finish_save_appvar_and_wait_for_key(void) {
    printf("calc_mism=%ld calc_count=%ld\n", host_calc_mismatch_count, host_calc_vector_count);
    exit(host_calc_mismatch_count == 0 && host_calc_vector_count == 311 ? 0 : 1);
}

void eclipse_fatal_error(const char *message_ascii, uint32_t offending_value) {
    printf("fatal: %s %lu\n", message_ascii, (unsigned long)offending_value);
    exit(2);
}
