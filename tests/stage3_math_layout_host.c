/* Exercise the production row layout with a proportional host test font. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHAT_LINE_MAX_LEN 92
#define C_BLUE_ACCENT 1
typedef struct {
    char text[CHAT_LINE_MAX_LEN];
    int indent, fraction_width;
} ChatLine;
static ChatLine chat_history[48];
static unsigned chat_line_count;
static bool invalid;

static int os_FontGetWidth(const char *s) {
    int width = 0;
    while (*s) width += (*s++ == 'i') ? 3 : 9;
    return width;
}
static void os_FontDrawText(const char *s, int x, int y) {
    if (x < 30 || x + os_FontGetWidth(s) > 304 || y < 0) invalid = true;
}
static void fill_rect(int x, int y, int w, int h, int color) {
    (void)h;
    (void)color;
    if (x < 30 || x + w > 304 || y < 0) invalid = true;
}
static void push_raw_chat_line(const char *s, int color, int guide, int indent, bool divider, bool box) {
    (void)color;
    (void)guide;
    if (chat_line_count >= 48 || strlen(s) >= CHAT_LINE_MAX_LEN || divider || !box) {
        invalid = true;
        return;
    }
    ChatLine *row = &chat_history[chat_line_count++];
    strcpy(row->text, s);
    row->indent = indent;
    row->fraction_width = 0;
}
#include "math_layout.inc"

/* Return the exact visual rows for structural checks on fractions and matrices. */
int layout_for_test(const char *text, char *out, size_t cap) {
    invalid = false;
    chat_line_count = 0;
    push_math_result(text);
    size_t used = 0;
    for (unsigned i = 0; i < chat_line_count; ++i) {
        ChatLine *row = &chat_history[i];
        int x = row->indent;
        for (const char *p = row->text; *p;) {
            int bytes;
            x += math_glyph(p, &bytes, x, 12, true);
            p += bytes;
        }
        if (x > 304 || row->fraction_width > MATH_ROW_WIDTH) return -1;
        int len = snprintf(out + used, cap - used, "%s%s\n", row->text, row->fraction_width ? "\t/" : "");
        if (len < 0 || (size_t)len >= cap - used) return -1;
        used += len;
    }
    return invalid ? -1 : (int)chat_line_count;
}

/* Indent in pixels of a row from the most recent layout_for_test call. */
int indent_of_row_for_test(int row_index) {
    return row_index < (int)chat_line_count ? chat_history[row_index].indent : -1;
}
