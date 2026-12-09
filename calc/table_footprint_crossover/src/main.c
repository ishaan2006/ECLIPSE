/* calc/table_footprint_crossover/src/main.c
   T074: Table footprint crossover benchmark (Lane K, Idea I108).
   Compares:
   1. Small interpolated tables (16-point, 32-point linear interpolation).
   2. Direct Flash tables (archived AppVar payload, 3 wait states, 0 RAM).
   3. RAM-resident tables (copied to zero-wait on-chip RAM).
   4. Staging copy cost (Flash -> RAM LDIR).
*/
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_archive_payload.h"
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "tables.h"

#define ARCHIVE_APPVAR_NAME "T074TB"
#define TEST_COUNT 1024u

static const volatile uint8_t *flash_sigmoid_table = NULL;
static const volatile uint8_t *flash_exp_table = NULL;

static uint8_t ram_sigmoid_table[256];
static uint8_t ram_exp_table[256];
static volatile uint8_t ram_staging_buffer[768];

static volatile uint32_t sink_accumulator = 0;

static inline uint8_t interp16_calc(uint8_t u, const uint8_t *table16) {
    uint8_t idx = u >> 4;
    uint8_t rem = u & 15;
    int16_t y0 = table16[idx];
    int16_t y1 = table16[idx + 1];
    return (uint8_t)(y0 + (((y1 - y0) * (int16_t)rem + 8) >> 4));
}

static inline uint8_t interp32_calc(uint8_t u, const uint8_t *table32) {
    uint8_t idx = u >> 3;
    uint8_t rem = u & 7;
    int16_t y0 = table32[idx];
    int16_t y1 = table32[idx + 1];
    return (uint8_t)(y0 + (((y1 - y0) * (int16_t)rem + 4) >> 3));
}

/* Kernels: 1024 lookups each */
static void kernel_interp16_sigmoid(void) {
    uint32_t acc = 0;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += interp16_calc(TEST_INPUTS[i], SIGMOID_16);
    }
    sink_accumulator = acc;
}

static void kernel_interp32_sigmoid(void) {
    uint32_t acc = 0;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += interp32_calc(TEST_INPUTS[i], SIGMOID_32);
    }
    sink_accumulator = acc;
}

static void kernel_flash_sigmoid(void) {
    uint32_t acc = 0;
    const volatile uint8_t *tbl = flash_sigmoid_table;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += tbl[TEST_INPUTS[i]];
    }
    sink_accumulator = acc;
}

static void kernel_ram_sigmoid(void) {
    uint32_t acc = 0;
    const uint8_t *tbl = ram_sigmoid_table;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += tbl[TEST_INPUTS[i]];
    }
    sink_accumulator = acc;
}

static void kernel_interp16_exp(void) {
    uint32_t acc = 0;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += interp16_calc(TEST_INPUTS[i], EXP_16);
    }
    sink_accumulator = acc;
}

static void kernel_flash_exp(void) {
    uint32_t acc = 0;
    const volatile uint8_t *tbl = flash_exp_table;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += tbl[TEST_INPUTS[i]];
    }
    sink_accumulator = acc;
}

static void kernel_ram_exp(void) {
    uint32_t acc = 0;
    const uint8_t *tbl = ram_exp_table;
    for (unsigned int i = 0; i < TEST_COUNT; i++) {
        acc += tbl[TEST_INPUTS[i]];
    }
    sink_accumulator = acc;
}

static void kernel_ldir_copy_256(void) {
    memcpy(ram_sigmoid_table, (const void *)flash_sigmoid_table, 256);
    sink_accumulator = ram_sigmoid_table[0] + ram_sigmoid_table[255];
}

static void kernel_ldir_copy_768(void) {
    memcpy((void *)ram_staging_buffer, (const void *)flash_sigmoid_table, 768);
    sink_accumulator = ram_staging_buffer[0] + ram_staging_buffer[767];
}

int main(void) {
    const volatile uint8_t *archive_payload = NULL;
    eclipse_result_block_begin();

    if (!find_archived_appvar_payload(ARCHIVE_APPVAR_NAME, &archive_payload)) {
        eclipse_fatal_error("T074TB appvar missing", 0);
        return 1;
    }

    flash_sigmoid_table = archive_payload;
    flash_exp_table = archive_payload + 256;

    /* Prepopulate RAM tables */
    memcpy(ram_sigmoid_table, (const void *)flash_sigmoid_table, 256);
    memcpy(ram_exp_table, (const void *)flash_exp_table, 256);

    /* Measure all kernels using shared benchmark protocol */
    eclipse_benchmark_statistics_t stats;

    eclipse_benchmark_measure_kernel_cycles(kernel_interp16_sigmoid, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("sig_i16", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_interp32_sigmoid, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("sig_i32", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_flash_sigmoid, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("sig_fla", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_ram_sigmoid, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("sig_ram", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_interp16_exp, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("exp_i16", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_flash_exp, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("exp_fla", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_ram_exp, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("exp_ram", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_ldir_copy_256, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("cpy_256", &stats);

    eclipse_benchmark_measure_kernel_cycles(kernel_ldir_copy_768, false, &stats);
    eclipse_benchmark_record_statistics_in_result_block("cpy_768", &stats);

    /* Hardware exact error & mismatch check over full 256 byte domain */
    uint32_t s16_max_err = 0, s16_mism = 0;
    uint32_t s32_max_err = 0, s32_mism = 0;
    uint32_t e16_max_err = 0, e16_mism = 0;
    uint32_t chk_fla = 0, chk_ram = 0, chk_i16 = 0, chk_i32 = 0;

    for (unsigned int u = 0; u < 256; u++) {
        uint8_t gold_sig = flash_sigmoid_table[u];
        uint8_t ram_sig = ram_sigmoid_table[u];
        uint8_t i16_sig = interp16_calc((uint8_t)u, SIGMOID_16);
        uint8_t i32_sig = interp32_calc((uint8_t)u, SIGMOID_32);

        chk_fla = chk_fla * 31u + gold_sig;
        chk_ram = chk_ram * 31u + ram_sig;
        chk_i16 = chk_i16 * 31u + i16_sig;
        chk_i32 = chk_i32 * 31u + i32_sig;

        uint32_t err16 = gold_sig > i16_sig ? (uint32_t)(gold_sig - i16_sig) : (uint32_t)(i16_sig - gold_sig);
        if (err16 > s16_max_err) s16_max_err = err16;
        if (err16 != 0) s16_mism++;

        uint32_t err32 = gold_sig > i32_sig ? (uint32_t)(gold_sig - i32_sig) : (uint32_t)(i32_sig - gold_sig);
        if (err32 > s32_max_err) s32_max_err = err32;
        if (err32 != 0) s32_mism++;

        uint8_t gold_exp = flash_exp_table[u];
        uint8_t i16_exp = interp16_calc((uint8_t)u, EXP_16);
        uint32_t err_e16 = gold_exp > i16_exp ? (uint32_t)(gold_exp - i16_exp) : (uint32_t)(i16_exp - gold_exp);
        if (err_e16 > e16_max_err) e16_max_err = err_e16;
        if (err_e16 != 0) e16_mism++;
    }

    eclipse_result_block_record("s16_max_err", s16_max_err);
    eclipse_result_block_record("s16_mism", s16_mism);
    eclipse_result_block_record("s32_max_err", s32_max_err);
    eclipse_result_block_record("s32_mism", s32_mism);
    eclipse_result_block_record("e16_max_err", e16_max_err);
    eclipse_result_block_record("e16_mism", e16_mism);
    eclipse_result_block_record("chk_fla", chk_fla);
    eclipse_result_block_record("chk_ram", chk_ram);
    eclipse_result_block_record("chk_i16", chk_i16);
    eclipse_result_block_record("chk_i32", chk_i32);

    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
