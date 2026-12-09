/* calc/eclipse_common/eclipse_result_block.h */
#ifndef ECLIPSE_RESULT_BLOCK_H
#define ECLIPSE_RESULT_BLOCK_H
#include <stdint.h>

#define ECLIPSE_RESULT_BLOCK_MAXIMUM_ENTRIES 64
#define ECLIPSE_RESULT_STATUS_RUNNING 0
#define ECLIPSE_RESULT_STATUS_COMPLETE 1
#define ECLIPSE_RESULT_STATUS_FATAL_ERROR 2

typedef struct {
    char measurement_name_ascii[16];      /* zero-padded, e.g. "nop_loop_1000" */
    uint32_t measured_value;              /* cycles, bytes, counts: unit is in the name */
} eclipse_result_entry_t;

typedef struct {
    char magic_ascii_8_bytes[8];          /* "ECLRSLT1", written at runtime (see .c) */
    uint8_t run_status;                   /* ECLIPSE_RESULT_STATUS_* */
    uint8_t number_of_valid_entries;
    char fatal_error_message_ascii[32];
    uint32_t fatal_error_offending_value;
    eclipse_result_entry_t entries[ECLIPSE_RESULT_BLOCK_MAXIMUM_ENTRIES];
} eclipse_result_block_t;

void eclipse_result_block_begin(void);
void eclipse_result_block_record(const char *measurement_name_ascii, uint32_t measured_value);
void eclipse_result_block_finish_save_appvar_and_wait_for_key(void);
void eclipse_fatal_error(const char *message_ascii, uint32_t offending_value);

#endif
