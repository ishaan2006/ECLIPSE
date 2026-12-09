/* calc/bench_hardware_profile/src/main.c
   E001 hardware profile (P1-T04.3). Program HWPROF. Reads only OS information; writes nothing to flash or archive.
   Values are recorded as numbers (the result block stores uint32 only). Field meanings: CEdev/include/ti/info.h
   (system_info_t) and CEdev/include/ti/vars.h (os_MemChk, os_ArcChk, os_TempFreeArc). */
#include <stdint.h>
#include <ti/info.h>
#include <ti/vars.h>
#include "../../eclipse_common/eclipse_result_block.h"

int main(void) {
    eclipse_result_block_begin();
    const system_info_t *system_info = os_GetSystemInfo();
    if (system_info == NULL) {
        eclipse_fatal_error("os_GetSystemInfo returned NULL", 0);
        return 1;
    }
    eclipse_result_block_record("os_major", system_info->osMajorVersion);
    eclipse_result_block_record("os_minor", system_info->osMinorVersion);
    eclipse_result_block_record("os_revision", system_info->osRevisionVersion);
    eclipse_result_block_record("os_build", system_info->osBuildVersion);
    eclipse_result_block_record("boot_major", system_info->bootMajorVersion);
    eclipse_result_block_record("boot_minor", system_info->bootMinorVersion);
    eclipse_result_block_record("boot_revision", system_info->bootRevisionVersion);
    eclipse_result_block_record("boot_build", system_info->bootBuildVersion);
    eclipse_result_block_record("hw_version", system_info->hardwareVersion);
    eclipse_result_block_record("hw_type", system_info->hardwareType);
    eclipse_result_block_record("hw_type2", system_info->hardwareType2);
    eclipse_result_block_record("language", system_info->language);

    void *free_ram_start = NULL;
    size_t free_ram_bytes = os_MemChk(&free_ram_start);
    eclipse_result_block_record("free_ram_bytes", (uint32_t)free_ram_bytes);

    os_ArcChk();
    eclipse_result_block_record("free_arc_bytes", (uint32_t)os_TempFreeArc);

    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
