/* calc/infer_stage3_chat/cas_overlay/cas_overlay_main.c
   Overlay side of the call: runs one CAS command and copies the side results into the loader's buffers
   (the overlay's own memory is overwritten by the next screen redraw). */
#include "stage3_cas.h"
#include "stage3_cas_overlay.h"
#include <stdio.h>

bool cas_overlay_main(struct stage3_cas_overlay_call *call);

bool cas_overlay_main(struct stage3_cas_overlay_call *call) {
    bool ok = stage3_cas_command(call->text, call->out, call->max_out);
    snprintf(call->exact_out, STAGE3_CAS_EXACT_BYTES, "%s", stage3_cas_last_exact());
    snprintf(call->method_out, STAGE3_CAS_METHOD_BYTES, "%s", stage3_cas_last_method());
    return ok;
}
