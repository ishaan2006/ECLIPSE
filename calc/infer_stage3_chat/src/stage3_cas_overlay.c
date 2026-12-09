/* calc/infer_stage3_chat/src/stage3_cas_overlay.c
   Calculator side of the CAS: copies the overlay image from archived AppVars ECLCAS0.. into VRAM, runs one
   command there, and restores the screen. Layout and reasons: stage3_cas_overlay.h. The host build links
   stage3_cas.c directly instead. */
#ifdef __TICE__
#include "stage3_cas.h"
#include "stage3_cas_overlay.h"
#include "../../eclipse_common/eclipse_archive_payload.h"
#include <stdio.h>
#include <string.h>
#include <sys/lcd.h>

static char cas_exact[STAGE3_CAS_EXACT_BYTES];
static char cas_method[STAGE3_CAS_METHOD_BYTES];

const char *stage3_cas_last_exact(void) { return cas_exact; }
const char *stage3_cas_last_method(void) { return cas_method; }

#define LCD_CONTROL_BITS_PER_PIXEL_MASK 0x0E /* bits 1-3: 0 = 1bpp, 6 = 16bpp 5:6:5 */
#define BLANK_FRAME_BYTES (LCD_WIDTH * LCD_HEIGHT / 8)

static uint24_t saved_lcd_control;
static uint16_t saved_palette[2];

/* Shows a plain frame (background with a thin bar in the middle) from the last 9,600 bytes of VRAM. */
static void show_blank_frame_while_overlay_runs(void) {
    uint8_t *frame = (uint8_t *)STAGE3_CAS_OVERLAY_BLANK_FRAME_ADDRESS;
    memset(frame, 0x00, BLANK_FRAME_BYTES);
    memset(frame + 119 * (LCD_WIDTH / 8) + 12, 0xFF, LCD_WIDTH / 8 - 24); /* one row, palette entry 1 */
    saved_lcd_control = lcd_Control;
    saved_palette[0] = lcd_Palette[0];
    saved_palette[1] = lcd_Palette[1];
    lcd_Palette[0] = 0x7FFF; /* 1:5:5:5 (R, G, B): white, like the chat background */
    lcd_Palette[1] = 0x119D; /* blue (37, 99, 235), like the progress bar */
    lcd_UpBase = STAGE3_CAS_OVERLAY_BLANK_FRAME_ADDRESS;
    lcd_Control = saved_lcd_control & ~(uint24_t)LCD_CONTROL_BITS_PER_PIXEL_MASK;
}

static void restore_screen_after_overlay(void) {
    lcd_Control = saved_lcd_control;
    lcd_UpBase = STAGE3_CAS_OVERLAY_BASE_ADDRESS;
    lcd_Palette[0] = saved_palette[0];
    lcd_Palette[1] = saved_palette[1];
    stage3_redraw_screen_after_cas_overlay();
}

/* Copies the image into VRAM. Returns NULL (and the reason in *error) when the AppVars are missing or wrong. */
static const struct stage3_cas_overlay_header *load_overlay_image(const char **error) {
    static const char part_names[][8] = {"ECLCAS0", "ECLCAS1", "ECLCAS2"};
    const volatile uint8_t *payload;
    if (!find_archived_appvar_payload(part_names[0], &payload)) {
        *error = "math engine missing: send ECLCAS0..";
        return NULL;
    }
    const struct stage3_cas_overlay_header *archived = (const struct stage3_cas_overlay_header *)payload;
    uint24_t image_bytes = archived->image_bytes;
    if (memcmp(archived->magic, STAGE3_CAS_OVERLAY_MAGIC, 8) != 0 ||
        archived->bss_start_address != STAGE3_CAS_OVERLAY_BASE_ADDRESS + image_bytes ||
        archived->bss_start_address + archived->bss_bytes > STAGE3_CAS_OVERLAY_LIMIT_ADDRESS) {
        *error = "math engine AppVar ECLCAS0 is damaged";
        return NULL;
    }
    uint8_t *destination = (uint8_t *)STAGE3_CAS_OVERLAY_BASE_ADDRESS;
    for (uint8_t part = 0; image_bytes; ++part) {
        if (part >= sizeof(part_names) / sizeof(part_names[0]) || (part && !find_archived_appvar_payload(part_names[part], &payload))) {
            *error = "math engine incomplete: send all ECLCAS AppVars";
            return NULL;
        }
        uint24_t chunk = image_bytes < STAGE3_CAS_OVERLAY_PART_BYTES ? image_bytes : STAGE3_CAS_OVERLAY_PART_BYTES;
        memcpy(destination, (const void *)payload, chunk);
        destination += chunk;
        image_bytes -= chunk;
    }
    const struct stage3_cas_overlay_header *header = (const struct stage3_cas_overlay_header *)STAGE3_CAS_OVERLAY_BASE_ADDRESS;
    memset((void *)header->bss_start_address, 0, header->bss_bytes);
    return header;
}

bool stage3_cas_command(const char *text, char *out, uint8_t max_out) {
    cas_exact[0] = '\0';
    cas_method[0] = '\0';
    if (!text || !out || max_out < 2) return false;
    show_blank_frame_while_overlay_runs();
    const char *error = NULL;
    const struct stage3_cas_overlay_header *header = load_overlay_image(&error);
    bool ok;
    if (header) {
        struct stage3_cas_overlay_call call = {text, out, max_out, cas_exact, cas_method};
        ok = ((bool (*)(struct stage3_cas_overlay_call *))header->entry_address)(&call);
    } else {
        snprintf(out, max_out, "%s", error);
        ok = true; /* the message is the answer the user sees */
    }
    restore_screen_after_overlay();
    return ok;
}
#endif
