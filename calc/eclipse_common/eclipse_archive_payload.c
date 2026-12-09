/* calc/eclipse_common/eclipse_archive_payload.c
   On the stand-in ROM (OS 5.3 in CEmu), the data pointer from os_ChkFindSym sits 12 + strlen(name) bytes
   before the AppVar payload (measured with a known-pattern AppVar and an MLPW/MLPI1 scan; see
   experiments/E006_int8_kernel_ladder/README.md). Every caller checks its first bytes at start-up, so a
   different convention on another OS fails loudly with a fatal error instead of giving wrong results. */
#include "eclipse_archive_payload.h"
#include <string.h>
#include <ti/vars.h>

bool find_archived_appvar_payload(const char *appvar_name, const volatile uint8_t **payload_out) {
    void *archive_entry = NULL;
    void *archive_data = NULL;
    if (!os_ChkFindSym(OS_TYPE_APPVAR, appvar_name, &archive_entry, &archive_data)) {
        return false;
    }
    unsigned int header_bytes_before_payload = 12u + (unsigned int)strlen(appvar_name);
    *payload_out = (const volatile uint8_t *)archive_data + header_bytes_before_payload;
    return true;
}
