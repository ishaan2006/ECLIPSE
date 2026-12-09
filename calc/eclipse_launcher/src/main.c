/* calc/eclipse_launcher/src/main.c
   P5-T03: program ECLIPSE shows the ECLIPSE menu and records which entry the user chose.

   The CE toolchain has no call that starts another program, so the launcher cannot run the entries itself.
   Each entry prints the name of the program to start from the [prgm] menu. Keys: 1 to 4 choose an entry,
   [clear] quits. The chosen entry (0 for quit) is written to the result block as chosen_menu_entry.
   The menu names must match the NAME field of each program makefile (checked by the test). */
#include <stdbool.h>
#include <stdint.h>
#include <ti/getcsc.h>
#include <ti/screen.h>
#include "../../eclipse_common/eclipse_result_block.h"

#define MENU_ENTRY_COUNT 4
#define NO_CHOICE 0

typedef struct {
    const char *menu_label;
    const char *program_name;
} menu_entry_t;

static const menu_entry_t menu_entries[MENU_ENTRY_COUNT] = {
    {"1 Story Stage 1: ", "LLAMAI"},
    {"2 Story Stage 2: ", "S2FWD"},
    {"3 Digits LGN: ", "LGNINF"},
    {"4 Benchmarks: ", "BENCHMIC"},
};

static void draw_menu(void) {
    os_ClrHome();
    os_PutStrFull("ECLIPSE");
    os_NewLine();
    for (uint8_t entry_index = 0; entry_index < MENU_ENTRY_COUNT; entry_index++) {
        os_PutStrFull(menu_entries[entry_index].menu_label);
        os_PutStrFull(menu_entries[entry_index].program_name);
        os_NewLine();
    }
    os_PutStrFull("Press 1-4, clear quits.");
}

/* Keypad codes are not contiguous (sk_2 is 0x1A, sk_1 is 0x22), so each key is mapped explicitly. */
static uint8_t menu_entry_for_key(uint8_t key) {
    switch (key) {
        case sk_1: return 1;
        case sk_2: return 2;
        case sk_3: return 3;
        case sk_4: return 4;
        default: return 0;
    }
}

static uint8_t read_menu_choice_key_until_valid(void) {
    while (true) {
        uint8_t key = os_GetCSC();
        if (key == sk_Clear) {
            return NO_CHOICE;
        }
        uint8_t entry = menu_entry_for_key(key);
        if (entry != 0) {
            return entry;
        }
    }
}

int main(void) {
    eclipse_result_block_begin();
    draw_menu();
    uint8_t chosen_menu_entry = read_menu_choice_key_until_valid();
    if (chosen_menu_entry != NO_CHOICE) {
        os_ClrHome();
        os_PutStrFull("Start from prgm: ");
        os_PutStrFull(menu_entries[chosen_menu_entry - 1].program_name);
        os_NewLine();
    }
    eclipse_result_block_record("menu_entries", MENU_ENTRY_COUNT);
    eclipse_result_block_record("chosen_entry", chosen_menu_entry);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
