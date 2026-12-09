/* calc/eclipse_common/eclipse_result_block.c */
#include "eclipse_result_block.h"
#include <string.h>
#include <ti/getcsc.h>
#ifdef ECLIPSE_SAVE_RESULT_APPVAR
#include <fileioc.h> /* needs LibLoad on the calculator; off for the CEmu self-test (RAM block is the primary channel) */
#endif

static eclipse_result_block_t eclipse_result_block;

/* The magic is built at runtime from a shifted literal so the literal "ECLRSLT1"
   never appears in the program image. Otherwise the host RAM scan could match code. */
static void write_magic_bytes_into_result_block(void) {
    static const char magic_minus_one[] = "DBKQRKS0";   /* each byte is magic - 1 */
    for (uint8_t byte_index = 0; byte_index < 8; byte_index++) {
        eclipse_result_block.magic_ascii_8_bytes[byte_index] = (char)(magic_minus_one[byte_index] + 1);
    }
}

void eclipse_result_block_begin(void) {
    memset(&eclipse_result_block, 0, sizeof(eclipse_result_block));
    write_magic_bytes_into_result_block();
    eclipse_result_block.run_status = ECLIPSE_RESULT_STATUS_RUNNING;
}

void eclipse_result_block_record(const char *measurement_name_ascii, uint32_t measured_value) {
    if (eclipse_result_block.number_of_valid_entries >= ECLIPSE_RESULT_BLOCK_MAXIMUM_ENTRIES) {
        eclipse_fatal_error("result block full", eclipse_result_block.number_of_valid_entries);
        return;
    }
    if (strlen(measurement_name_ascii) >= sizeof(eclipse_result_block.entries[0].measurement_name_ascii)) {
        eclipse_fatal_error("measurement name too long", (uint32_t)strlen(measurement_name_ascii));
        return;
    }
    eclipse_result_entry_t *entry = &eclipse_result_block.entries[eclipse_result_block.number_of_valid_entries];
    strcpy(entry->measurement_name_ascii, measurement_name_ascii);
    entry->measured_value = measured_value;
    eclipse_result_block.number_of_valid_entries++;
}

static void save_result_block_to_appvar_named_eclres(void) {
#ifdef ECLIPSE_SAVE_RESULT_APPVAR
    uint8_t appvar_handle = ti_Open("ECLRES", "w");
    if (appvar_handle == 0) {
        return; /* saving is best-effort; the RAM block is the primary channel in CEmu */
    }
    ti_Write(&eclipse_result_block, sizeof(eclipse_result_block), 1, appvar_handle);
    ti_Close(appvar_handle);
#endif
}

void eclipse_result_block_finish_save_appvar_and_wait_for_key(void) {
    eclipse_result_block.run_status = ECLIPSE_RESULT_STATUS_COMPLETE;
    save_result_block_to_appvar_named_eclres();
    while (!os_GetCSC()) { /* wait: keeps RAM intact for the host scan */ }
}

void eclipse_fatal_error(const char *message_ascii, uint32_t offending_value) {
    strncpy(eclipse_result_block.fatal_error_message_ascii, message_ascii,
            sizeof(eclipse_result_block.fatal_error_message_ascii));
    eclipse_result_block.fatal_error_offending_value = offending_value;
    eclipse_result_block.run_status = ECLIPSE_RESULT_STATUS_FATAL_ERROR;
    save_result_block_to_appvar_named_eclres();
    while (!os_GetCSC()) { }
}
