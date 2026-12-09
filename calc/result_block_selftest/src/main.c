/* calc/result_block_selftest/src/main.c
   Acceptance program for P1-T01/P1-T02: records test_value=12345 and saves ECLRES. */
#include <stddef.h>
#include <stdint.h>
#include "../../eclipse_common/eclipse_result_block.h"

_Static_assert(sizeof(eclipse_result_block_t) == 1326, "result block layout differs from host decoder (1326 bytes)");
_Static_assert(offsetof(eclipse_result_block_t, fatal_error_offending_value) == 44 ||
               offsetof(eclipse_result_block_t, fatal_error_offending_value) == 42,
               "unexpected fatal_error_offending_value offset");

int main(void) {
    eclipse_result_block_begin();
    eclipse_result_block_record("test_value", 12345);
    eclipse_result_block_record("struct_bytes", (uint32_t)sizeof(eclipse_result_block_t));
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
