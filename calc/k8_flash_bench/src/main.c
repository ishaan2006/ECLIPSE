#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"

#define MAX_APPVARS 64
#define MAX_SEGS 512

typedef struct __attribute__((packed)) {
    uint8_t appvar_idx;
    uint16_t offset;
    uint16_t length;
} k8_seg_t;

static char g_names[MAX_APPVARS][9];
static k8_seg_t g_segs[MAX_SEGS];
static uint16_t g_num_appvars = 0;
static uint16_t g_num_segs = 0;

static uint16_t read_u16(const volatile uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static unsigned int run_flash_read_pass(void) {
    uint8_t prev_idx = 0xFFu;
    const volatile uint8_t *base = NULL;
    unsigned int h = 0x811c9du;

    for (uint16_t s = 0; s < g_num_segs; ++s) {
        uint8_t idx = g_segs[s].appvar_idx;
        if (idx != prev_idx) {
            prev_idx = idx;
            if (!find_archived_appvar_payload(g_names[idx], &base)) {
                eclipse_fatal_error("missing weight appvar", idx);
                return 0;
            }
        }
        const volatile uint8_t *p = base + g_segs[s].offset;
        uint16_t n = g_segs[s].length;
        while (n >= 4u) {
            h = (h << 5) - h + p[0];
            h = (h << 5) - h + p[1];
            h = (h << 5) - h + p[2];
            h = (h << 5) - h + p[3];
            p += 4;
            n -= 4u;
        }
        while (n--) {
            h = (h << 5) - h + *p++;
        }
    }
    return h;
}

int main(void) {
    const volatile uint8_t *man = NULL;
    eclipse_result_block_begin();
    if (!find_archived_appvar_payload("E8MAN", &man)) {
        eclipse_fatal_error("E8MAN not found", 0);
        return 1;
    }
    g_num_appvars = read_u16(man);
    man += 2;
    if (g_num_appvars > MAX_APPVARS) {
        eclipse_fatal_error("too many appvars", g_num_appvars);
        return 1;
    }
    for (uint16_t i = 0; i < g_num_appvars; ++i) {
        for (int j = 0; j < 9; ++j) {
            g_names[i][j] = (char)man[j];
        }
        g_names[i][8] = '\0';
        man += 9;
    }
    g_num_segs = read_u16(man);
    man += 2;
    if (g_num_segs > MAX_SEGS) {
        eclipse_fatal_error("too many segs", g_num_segs);
        return 1;
    }
    for (uint16_t s = 0; s < g_num_segs; ++s) {
        g_segs[s].appvar_idx = man[0];
        g_segs[s].offset = read_u16(man + 1);
        g_segs[s].length = read_u16(man + 3);
        man += 5;
    }

    /* Single timed pass (captures cold 8 KB flash cache + AppVar/sector crossings) */
    start_32k_tick_timer_on_timer_2();
    unsigned int checksum = run_flash_read_pass();
    uint32_t ticks = read_32k_tick_timer_on_timer_2();

    eclipse_result_block_record("k8_ticks", ticks);
    eclipse_result_block_record("k8_checksum", (uint32_t)checksum);
    eclipse_result_block_record("k8_segs", g_num_segs);
    eclipse_result_block_record("k8_appvars", g_num_appvars);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
