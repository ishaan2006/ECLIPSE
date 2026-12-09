/* calc/bench_memory_regions/src/main.c
   E003 memory access costs (P1-T04.2). Program BENCHMEM.

   Regions: RAM (static array in this program), VRAM (0xD40000, read in place), and archive (AppVar ECMEM, read in
   place from flash via os_ChkFindSym). Patterns: sequential, and strided (stride 1009 elements, coprime with every
   length used here, so the walk visits every element once). Widths: 8-bit (uint8_t) and 24-bit (unsigned int, which
   must be 3 bytes on eZ80 in ADL mode; checked below).

   Strided walks track a BYTE offset and wrap it at the byte length. Indexing a 3-byte element as index * 3 becomes a
   multiply library call (E002: about 416 cycles), which would be measured as memory cost. Sequential walks index
   elements directly (the compiler strength-reduces them to pointer steps, no multiply).

   Every loop body stores to a volatile sink, so clang cannot fold the walk into a closed form (folding happened
   in the first build and gave "too good" numbers). Each baseline has the same loop shape and offset arithmetic but
   no memory read; the host subtracts it. Element counts are fixed (see the experiment README):
   8-bit small 8192, large 30000; 24-bit small 2730, large 10000. */
#include <stdbool.h>
#include <stdint.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_benchmark_protocol.h"
#include "../../eclipse_common/eclipse_result_block.h"

_Static_assert(sizeof(unsigned int) == 3, "24-bit reads need a 3-byte unsigned int (eZ80 ADL mode)");

#define ELEMENTS_8_BIT_SMALL 8192u
#define ELEMENTS_8_BIT_LARGE 30000u  /* BSS+heap window is about 61 KB (CEdev/meta/makefile.mk), so not 64 KB */
#define ELEMENTS_24_BIT_SMALL 2730u
#define ELEMENTS_24_BIT_LARGE 10000u
#define STRIDE_BYTES_8_BIT 1009u     /* 1 * 1009 elements */
#define STRIDE_BYTES_24_BIT 3027u    /* 3 * 1009 bytes = 1009 elements */
#define VRAM_BASE_ADDRESS 0xD40000u
#define ARCHIVE_APPVAR_NAME "ECMEM"

static uint8_t ram_region_bytes[ELEMENTS_8_BIT_LARGE];
/* 24-bit sink: the accumulators are unsigned int (3 bytes); a 32-bit sink crashes the eZ80 backend next to them. */
static volatile unsigned int measurement_sink;

/* Set by measure_one_configuration_and_record before each kernel runs. */
static const volatile uint8_t *selected_region_base_bytes;
static unsigned int selected_number_of_elements;

static void kernel_8_bit_sequential_read(void) {
    const volatile uint8_t *bytes = selected_region_base_bytes;
    unsigned int accumulator = 0;
    for (unsigned int element_index = 0; element_index < selected_number_of_elements; element_index++) {
        accumulator += bytes[element_index];
        measurement_sink = accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_8_bit_strided_read(void) {
    const volatile uint8_t *bytes = selected_region_base_bytes;
    const unsigned int byte_length = selected_number_of_elements;
    unsigned int accumulator = 0;
    unsigned int byte_offset = 0;
    for (unsigned int step = 0; step < selected_number_of_elements; step++) {
        accumulator += bytes[byte_offset];
        measurement_sink = accumulator;
        byte_offset += STRIDE_BYTES_8_BIT;
        if (byte_offset >= byte_length) {
            byte_offset -= byte_length;
        }
    }
    measurement_sink = accumulator;
}

static void kernel_24_bit_sequential_read(void) {
    const volatile unsigned int *words = (const volatile unsigned int *)selected_region_base_bytes;
    unsigned int accumulator = 0;
    for (unsigned int element_index = 0; element_index < selected_number_of_elements; element_index++) {
        accumulator += words[element_index];
        measurement_sink = accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_24_bit_strided_read(void) {
    const volatile uint8_t *bytes = selected_region_base_bytes;
    const unsigned int byte_length = selected_number_of_elements * 3u;
    unsigned int accumulator = 0;
    unsigned int byte_offset = 0;
    for (unsigned int step = 0; step < selected_number_of_elements; step++) {
        accumulator += *(const volatile unsigned int *)(bytes + byte_offset);
        measurement_sink = accumulator;
        byte_offset += STRIDE_BYTES_24_BIT;
        if (byte_offset >= byte_length) {
            byte_offset -= byte_length;
        }
    }
    measurement_sink = accumulator;
}

/* Baselines: same loop shape and offset arithmetic, no memory read. */
static void kernel_sequential_index_only_no_read(void) {
    unsigned int accumulator = 0;
    for (unsigned int element_index = 0; element_index < selected_number_of_elements; element_index++) {
        accumulator += element_index;
        measurement_sink = accumulator;
    }
    measurement_sink = accumulator;
}

static void kernel_8_bit_strided_offset_only_no_read(void) {
    const unsigned int byte_length = selected_number_of_elements;
    unsigned int accumulator = 0;
    unsigned int byte_offset = 0;
    for (unsigned int step = 0; step < selected_number_of_elements; step++) {
        accumulator += byte_offset;
        measurement_sink = accumulator;
        byte_offset += STRIDE_BYTES_8_BIT;
        if (byte_offset >= byte_length) {
            byte_offset -= byte_length;
        }
    }
    measurement_sink = accumulator;
}

static void kernel_24_bit_strided_offset_only_no_read(void) {
    const unsigned int byte_length = selected_number_of_elements * 3u;
    unsigned int accumulator = 0;
    unsigned int byte_offset = 0;
    for (unsigned int step = 0; step < selected_number_of_elements; step++) {
        accumulator += byte_offset;
        measurement_sink = accumulator;
        byte_offset += STRIDE_BYTES_24_BIT;
        if (byte_offset >= byte_length) {
            byte_offset -= byte_length;
        }
    }
    measurement_sink = accumulator;
}

static void measure_one_configuration_and_record(const char *measurement_name_ascii,
                                                 void (*kernel_under_test)(void),
                                                 const volatile uint8_t *region_base_bytes,
                                                 unsigned int number_of_elements) {
    if (region_base_bytes == NULL || number_of_elements == 0) {
        eclipse_fatal_error("bad region or element count", number_of_elements);
        return;
    }
    selected_region_base_bytes = region_base_bytes;
    selected_number_of_elements = number_of_elements;
    eclipse_benchmark_statistics_t statistics;
    eclipse_benchmark_measure_kernel_cycles(kernel_under_test, true, &statistics);
    eclipse_result_block_record(measurement_name_ascii, statistics.median_cycles);
}

int main(void) {
    void *archive_entry = NULL;
    void *archive_data = NULL;
    eclipse_result_block_begin();
    if (!os_ChkFindSym(OS_TYPE_APPVAR, ARCHIVE_APPVAR_NAME, &archive_entry, &archive_data)) {
        eclipse_fatal_error("ECMEM appvar not found", 0);
        return 1;
    }
    const volatile uint8_t *ram_base = ram_region_bytes;
    const volatile uint8_t *vram_base = (const volatile uint8_t *)VRAM_BASE_ADDRESS;
    const volatile uint8_t *archive_base = (const volatile uint8_t *)archive_data;

    measure_one_configuration_and_record("base_8_seq_s", kernel_sequential_index_only_no_read, ram_base, ELEMENTS_8_BIT_SMALL);
    measure_one_configuration_and_record("ram_8_seq_s", kernel_8_bit_sequential_read, ram_base, ELEMENTS_8_BIT_SMALL);
    measure_one_configuration_and_record("vram_8_seq_s", kernel_8_bit_sequential_read, vram_base, ELEMENTS_8_BIT_SMALL);
    measure_one_configuration_and_record("arch_8_seq_s", kernel_8_bit_sequential_read, archive_base, ELEMENTS_8_BIT_SMALL);

    measure_one_configuration_and_record("base_8_seq_L", kernel_sequential_index_only_no_read, ram_base, ELEMENTS_8_BIT_LARGE);
    measure_one_configuration_and_record("ram_8_seq_L", kernel_8_bit_sequential_read, ram_base, ELEMENTS_8_BIT_LARGE);
    measure_one_configuration_and_record("vram_8_seq_L", kernel_8_bit_sequential_read, vram_base, ELEMENTS_8_BIT_LARGE);
    measure_one_configuration_and_record("arch_8_seq_L", kernel_8_bit_sequential_read, archive_base, ELEMENTS_8_BIT_LARGE);

    measure_one_configuration_and_record("base_8_str_s", kernel_8_bit_strided_offset_only_no_read, ram_base, ELEMENTS_8_BIT_SMALL);
    measure_one_configuration_and_record("ram_8_str_s", kernel_8_bit_strided_read, ram_base, ELEMENTS_8_BIT_SMALL);
    measure_one_configuration_and_record("vram_8_str_s", kernel_8_bit_strided_read, vram_base, ELEMENTS_8_BIT_SMALL);
    measure_one_configuration_and_record("arch_8_str_s", kernel_8_bit_strided_read, archive_base, ELEMENTS_8_BIT_SMALL);

    measure_one_configuration_and_record("base_8_str_L", kernel_8_bit_strided_offset_only_no_read, ram_base, ELEMENTS_8_BIT_LARGE);
    measure_one_configuration_and_record("ram_8_str_L", kernel_8_bit_strided_read, ram_base, ELEMENTS_8_BIT_LARGE);
    measure_one_configuration_and_record("vram_8_str_L", kernel_8_bit_strided_read, vram_base, ELEMENTS_8_BIT_LARGE);
    measure_one_configuration_and_record("arch_8_str_L", kernel_8_bit_strided_read, archive_base, ELEMENTS_8_BIT_LARGE);

    measure_one_configuration_and_record("base_24_seq_s", kernel_sequential_index_only_no_read, ram_base, ELEMENTS_24_BIT_SMALL);
    measure_one_configuration_and_record("ram_24_seq_s", kernel_24_bit_sequential_read, ram_base, ELEMENTS_24_BIT_SMALL);
    measure_one_configuration_and_record("vram_24_seq_s", kernel_24_bit_sequential_read, vram_base, ELEMENTS_24_BIT_SMALL);
    measure_one_configuration_and_record("arch_24_seq_s", kernel_24_bit_sequential_read, archive_base, ELEMENTS_24_BIT_SMALL);

    measure_one_configuration_and_record("base_24_seq_L", kernel_sequential_index_only_no_read, ram_base, ELEMENTS_24_BIT_LARGE);
    measure_one_configuration_and_record("ram_24_seq_L", kernel_24_bit_sequential_read, ram_base, ELEMENTS_24_BIT_LARGE);
    measure_one_configuration_and_record("vram_24_seq_L", kernel_24_bit_sequential_read, vram_base, ELEMENTS_24_BIT_LARGE);
    measure_one_configuration_and_record("arch_24_seq_L", kernel_24_bit_sequential_read, archive_base, ELEMENTS_24_BIT_LARGE);

    measure_one_configuration_and_record("base_24_str_s", kernel_24_bit_strided_offset_only_no_read, ram_base, ELEMENTS_24_BIT_SMALL);
    measure_one_configuration_and_record("ram_24_str_s", kernel_24_bit_strided_read, ram_base, ELEMENTS_24_BIT_SMALL);
    measure_one_configuration_and_record("vram_24_str_s", kernel_24_bit_strided_read, vram_base, ELEMENTS_24_BIT_SMALL);
    measure_one_configuration_and_record("arch_24_str_s", kernel_24_bit_strided_read, archive_base, ELEMENTS_24_BIT_SMALL);

    measure_one_configuration_and_record("base_24_str_L", kernel_24_bit_strided_offset_only_no_read, ram_base, ELEMENTS_24_BIT_LARGE);
    measure_one_configuration_and_record("ram_24_str_L", kernel_24_bit_strided_read, ram_base, ELEMENTS_24_BIT_LARGE);
    measure_one_configuration_and_record("vram_24_str_L", kernel_24_bit_strided_read, vram_base, ELEMENTS_24_BIT_LARGE);
    measure_one_configuration_and_record("arch_24_str_L", kernel_24_bit_strided_read, archive_base, ELEMENTS_24_BIT_LARGE);

    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
