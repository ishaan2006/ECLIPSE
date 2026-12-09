/* calc/infer_stage3_chat/src/stage3_cas_overlay.h
   The computed CAS does not fit in the program image (free RAM), so on the calculator it is linked as a separate
   image for the LCD framebuffer (VRAM, 0xD40000), stored in archived AppVars ECLCAS0/ECLCAS1, and copied into
   VRAM for each command while the screen shows a blank 1bpp frame. Layout shared by the loader
   (stage3_cas_overlay.c) and the overlay build (cas_overlay/). */
#ifndef STAGE3_CAS_OVERLAY_H
#define STAGE3_CAS_OVERLAY_H
#include <stdbool.h>
#include <stdint.h>

#define STAGE3_CAS_OVERLAY_BASE_ADDRESS 0xD40000
#define STAGE3_CAS_OVERLAY_MAGIC "ECLCAS01"
/* Every AppVar part except the last holds exactly this many bytes of the image. */
#define STAGE3_CAS_OVERLAY_PART_BYTES 65000u
/* End of VRAM is a 1bpp blank frame (320*240/8 bytes); below it, the overlay's own stack. */
#define STAGE3_CAS_OVERLAY_BLANK_FRAME_ADDRESS 0xD63280
#define STAGE3_CAS_OVERLAY_STACK_BYTES 8192u
#define STAGE3_CAS_OVERLAY_LIMIT_ADDRESS (STAGE3_CAS_OVERLAY_BLANK_FRAME_ADDRESS - STAGE3_CAS_OVERLAY_STACK_BYTES)

struct stage3_cas_overlay_header {
    char magic[8];
    uint24_t image_bytes;        /* from the base address to the end of .data */
    uint24_t bss_start_address;
    uint24_t bss_bytes;
    uint24_t entry_address;      /* bool entry(struct stage3_cas_overlay_call *) */
};

struct stage3_cas_overlay_call {
    const char *text;
    char *out;
    uint8_t max_out;
    char *exact_out;             /* STAGE3_CAS_EXACT_BYTES */
    char *method_out;            /* STAGE3_CAS_METHOD_BYTES */
};

#define STAGE3_CAS_EXACT_BYTES 96
#define STAGE3_CAS_METHOD_BYTES 40

/* Implemented by main.c: the overlay overwrote the framebuffer, so everything must be drawn again. */
void stage3_redraw_screen_after_cas_overlay(void);

#endif
