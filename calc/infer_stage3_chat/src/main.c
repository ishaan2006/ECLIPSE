/* calc/infer_stage3_chat/src/main.c
   ECLCHAT: Stage 3 calculator chat inference program for TI-84 Plus CE.
   Cabri Jr-inspired sleek, sharp, precision engineering GUI:
     - Header bar (0..21 px): Dark graphite (#111827), hairline border, sharp rectangular [STE] & [A] badges
     - Transcript viewport (22..184 px): Pure crisp canvas, 2px precision speaker guides, hairline dividers, sharp CAS result boxes
     - Input box (186..210 px): Sharp 1px bordered field, cobalt prompt, 1px hairline cursor
     - Softkey tabs (214..237 px): 5 Cabri-style sharp rectangular function tabs aligned over [Y=] [WINDOW] [ZOOM] [TRACE] [GRAPH]
*/

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ti/getcsc.h>
#include <ti/screen.h>
#include <ti/ui.h>
#include <ti/vars.h>

#include "../../eclipse_common/eclipse_archive_payload.h"
#include "stage3_archive_loader.h"
#include "stage3_autocomplete.h"
#include "stage3_bpe_encoder.h"
#include "stage3_calc_eval.h"
#include "stage3_cas_overlay.h"
#include "stage3_model.h"

#define LCD_WIDTH 320
#define LCD_HEIGHT 240

#define RGB565(r, g, b) ((((uint16_t)(r) >> 3) << 11) | (((uint16_t)(g) >> 2) << 5) | ((uint16_t)(b) >> 3))

#define C_BG           RGB565(255, 255, 255) /* Pure crisp white canvas */
#define C_HEADER_BG    RGB565(15, 23, 42)    /* #0F172A Dark midnight */
#define C_HEADER_LINE  RGB565(51, 65, 85)    /* Hairline */
#define C_HEADER_TXT   RGB565(255, 255, 255)
#define C_BORDER_DARK  RGB565(156, 163, 175) /* Sharp 1px gray border */
#define C_BORDER_LIGHT RGB565(229, 231, 235) /* Subtle 1px divider */
#define C_TXT_BLACK    RGB565(15, 23, 42)    /* Deep high-contrast text */
#define C_TXT_MUTED    RGB565(100, 116, 139)
#define C_BLUE_ACCENT  RGB565(29, 78, 216)   /* Deep cobalt blue */
#define C_GREEN_ACCENT RGB565(5, 150, 105)   /* Precision emerald green */
#define C_AMBER_ACCENT RGB565(217, 119, 6)   /* Amber gold */

#define INPUT_CAPACITY 128
#define TOKEN_PIECE_MAX 24
#define PIECE_TABLE_APPVAR "S3TKN"
#define PIECE_RECORD_BYTES 27

#define MAX_CHAT_LINES 48
#define VISIBLE_CHAT_LINES 11
#define CHAT_LINE_MAX_LEN 92
#define MAX_GEN_STEPS 45

/* Special tokens */
#define TOK_USER 3
#define TOK_BOT 4
#define TOK_END 5
#define TOK_CALC_OPEN 6
#define TOK_CALC_CLOSE 7
#define TOK_STE 8
#define TOK_SPACE 929

typedef struct {
    char text[CHAT_LINE_MAX_LEN];
    uint16_t text_color;
    uint16_t guide_color;
    uint8_t indent;
    bool is_divider;
    bool is_cas_box;
    uint16_t fraction_width;
} ChatLine;

static ChatLine chat_history[MAX_CHAT_LINES];
static uint8_t chat_line_count = 0;
static int16_t chat_scroll_offset = 0;

static Stage3ModelIO model_io;
static Stage3ModelState model_state;
static bool model_ready = false;

static const volatile uint8_t *tokenizer_bytes = NULL;

static char input_buf[INPUT_CAPACITY];
static char last_prompt_buf[INPUT_CAPACITY];
static uint8_t input_len = 0;
static uint8_t input_cursor = 0;

static uint8_t chat_mode = 0;     /* 0: STE, 1: STEP */
static uint8_t quick_bar_page = 0;/* 0: default/autocomplete, 1: CAS practice prompts, 2..4: CAS prefixes */
static bool alpha_lock = false;
static bool deep_chain = false;   /* [2nd] toggles 2-hop default vs 4-hop deep chain */
static bool show_sample_prompts = true;

static const char *const cas_bar_labels[4][STAGE3_AUTOCOMPLETE_SLOTS] = {
    {"PARTS", "QUART", "CUBIC", "EIG2", "DET3"},
    {"INT", "DIFF", "LIM", "ODE", "STEP"},
    {"EXPD", "FACT", "SOLV", "AT", "DET"},
    {"RREF", "RANK", "SOLV", "INV", "EIG"}
};
static const char *const cas_bar_inserts[4][STAGE3_AUTOCOMPLETE_SLOTS] = {
    {"int x^2*sin(3x)", "solve x^4-10x^3+35x^2-50x+24=0", "factor 6x^3-11x^2+6x-1", "eig [[4,1],[2,3]]", "det [[2,0,1],[1,3,2],[1,1,1]]"},
    {"int ", "diff ", "lim ", "ode ", "step "},
    {"expand ", "factor ", "solve ", "at ", "det "},
    {"rref ", "rank ", "linsolve ", "inv ", "eig "}
};

/* Default prompts on the five softkeys at startup: three hard but fair, then two brutal. */
static const char *const sample_prompt_labels[STAGE3_AUTOCOMPLETE_SLOTS] = {
    "PARTS", "PFRAC", "INV3", "BRUT1", "BRUT2"
};
static const char *const sample_prompt_texts[STAGE3_AUTOCOMPLETE_SLOTS] = {
    "int x^3*e^x",
    "int 1/(x^2*(x+1)),1,2",
    "inv [[1,2,3],[4,5,6],[7,8,10]]",
    "solve x^4-2x^3-13x^2+14x+24=0",
    "eig [[2,1,1],[1,3,2],[1,0,0]]"
};

static uint16_t current_suggestions[STAGE3_AUTOCOMPLETE_SLOTS];

static void fill_rect(int x0, int y0, int w, int h, uint16_t c) {
    volatile uint16_t *v = (volatile uint16_t *)0xD40000;
    if (x0 < 0) { w += x0; x0 = 0; }
    if (y0 < 0) { h += y0; y0 = 0; }
    if (x0 + w > LCD_WIDTH) w = LCD_WIDTH - x0;
    if (y0 + h > LCD_HEIGHT) h = LCD_HEIGHT - y0;
    if (w <= 0 || h <= 0) return;
    for (int y = y0; y < y0 + h; ++y) {
        volatile uint16_t *row = v + (y * LCD_WIDTH + x0);
        for (int x = 0; x < w; ++x) {
            row[x] = c;
        }
    }
}

static void draw_box(int x, int y, int w, int h, uint16_t border_col, uint16_t bg_col) {
    fill_rect(x, y, w, h, bg_col);
    fill_rect(x, y, w, 1, border_col);         /* Top */
    fill_rect(x, y + h - 1, w, 1, border_col); /* Bottom */
    fill_rect(x, y, 1, h, border_col);         /* Left */
    fill_rect(x + w - 1, y, 1, h, border_col); /* Right */
}

static void decode_token_to_text(uint16_t token_id, char *out, uint8_t max_out) {
    out[0] = '\0';
    if (!tokenizer_bytes || token_id >= STAGE3_MODEL_VOCAB || max_out == 0) return;
    const volatile uint8_t *rec = tokenizer_bytes + 4 + (uint32_t)token_id * PIECE_RECORD_BYTES;
    uint8_t len = rec[0];
    uint8_t out_i = 0;
    for (uint8_t i = 0; i < len && out_i + 1 < max_out; ) {
        if (i + 2 < len && rec[1 + i] == 0xE2 && rec[2 + i] == 0x96 && rec[3 + i] == 0x81) {
            out[out_i++] = ' ';
            i += 3;
        } else {
            out[out_i++] = (char)rec[1 + i];
            i += 1;
        }
    }
    out[out_i] = '\0';
}

static void push_raw_chat_line(const char *text, uint16_t text_color, uint16_t guide_color,
                               uint8_t indent, bool is_div, bool is_box) {
    if (chat_line_count >= MAX_CHAT_LINES) {
        for (int i = 0; i < MAX_CHAT_LINES - 1; ++i) {
            chat_history[i] = chat_history[i + 1];
        }
        chat_line_count = MAX_CHAT_LINES - 1;
    }
    ChatLine *cl = &chat_history[chat_line_count++];
    int l = (int)strlen(text);
    if (l >= CHAT_LINE_MAX_LEN) l = CHAT_LINE_MAX_LEN - 1;
    memcpy(cl->text, text, l);
    cl->text[l] = '\0';
    cl->text_color = text_color;
    cl->guide_color = guide_color;
    cl->indent = indent;
    cl->is_divider = is_div;
    cl->is_cas_box = is_box;
    cl->fraction_width = 0;
    chat_scroll_offset = 0;
}

#include "math_layout.inc"

#define MAX_CHAT_LINE_PX 292

static void push_text_rows(const char *msg, uint16_t text_color, uint16_t guide_color) {
    const char *p = msg;
    while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;

        char buf[CHAT_LINE_MAX_LEN];
        int len = 0;
        int last_space = -1;
        while (p[len] && len + 1 < CHAT_LINE_MAX_LEN) {
            buf[len] = p[len];
            buf[len + 1] = '\0';
            if ((int)os_FontGetWidth(buf) > MAX_CHAT_LINE_PX) {
                break;
            }
            if (p[len] == ' ') last_space = len;
            len++;
        }
        if (!p[len]) {
            push_raw_chat_line(p, text_color, guide_color, 15, false, false);
            break;
        }
        int split = (last_space > 4) ? last_space : len;
        if (split <= 0) split = 1;
        memcpy(buf, p, split);
        buf[split] = '\0';
        push_raw_chat_line(buf, text_color, guide_color, 15, false, false);
        p += split;
    }
}

static void add_chat_entry(const char *speaker, uint16_t speaker_color, uint16_t guide_color,
                           const char *msg, uint16_t text_color, bool is_cas) {
    if (chat_line_count > 0) {
        push_raw_chat_line("", 0, 0, 0, true, false);
    }
    if (speaker && speaker[0]) {
        push_raw_chat_line(speaker, speaker_color, guide_color, 15, false, false);
    }
    if (is_cas) push_math_result(msg);
    else push_text_rows(msg, text_color, guide_color);
}

static void push_tool_text(const char *text, bool solve) {
    static char line[248];
    const char *arrow = strstr(text, " -> ");
    if (arrow) {
        snprintf(line, sizeof(line), "Step: %.*s", (int)(arrow - text), text);
        push_text_rows(line, C_AMBER_ACCENT, C_BLUE_ACCENT);
        text = arrow + 4;
    }
    snprintf(line, sizeof(line), "%s%s", solve && *text == 'x' ? "" : "= ", text);
    push_math_result(line);
}

static void draw_spinner_and_progress(int step, int max_steps) {
    static const char spin[4] = {'|', '/', '-', '\\'};

    /* 1. Sleek glowing cobalt progress hairline bar */
    int pw = (step * 320) / max_steps;
    if (pw > 320) pw = 320;
    fill_rect(0, 21, pw, 2, RGB565(37, 99, 235));
    if (pw < 320) fill_rect(pw, 21, 320 - pw, 2, C_HEADER_LINE);

    /* 2. Center Thinking / Progress Badge */
    draw_box(108, 2, 104, 17, RGB565(37, 99, 235), RGB565(30, 41, 59));
    char buf[20];
    snprintf(buf, sizeof(buf), "GEN %c %2d/%2d", spin[step % 4], step, max_steps);
    os_SetDrawFGColor(RGB565(255, 255, 255));
    os_SetDrawBGColor(RGB565(30, 41, 59));
    os_FontDrawText(buf, 116, 5);
}

static void draw_header_bar(void);

static void clear_spinner_and_progress(void) {
    fill_rect(0, 21, 320, 2, C_HEADER_LINE);
    fill_rect(108, 2, 104, 17, C_HEADER_BG);
    draw_header_bar();
}

static void draw_header_bar(void) {
    fill_rect(0, 0, LCD_WIDTH, 21, C_HEADER_BG);
    fill_rect(0, 21, LCD_WIDTH, 1, C_HEADER_LINE);

    os_SetDrawFGColor(C_HEADER_TXT);
    os_SetDrawBGColor(C_HEADER_BG);
    os_FontDrawText("ECLIPSE AI", 8, 5);

    /* Sharp rectangular hop-depth badge ([2nd] toggles 2-hop vs 4-hop deep chain) */
    uint16_t h_border = deep_chain ? RGB565(217, 119, 6) : RGB565(75, 85, 99);
    uint16_t h_bg = deep_chain ? RGB565(120, 53, 15) : RGB565(31, 41, 55);
    draw_box(168, 2, 46, 17, h_border, h_bg);
    os_SetDrawFGColor(deep_chain ? RGB565(254, 243, 199) : RGB565(156, 163, 175));
    os_SetDrawBGColor(h_bg);
    os_FontDrawText(deep_chain ? "(4H)" : "(2H)", 178, 5);

    /* Sharp rectangular STE/STEP mode badge */
    uint16_t mode_border = (chat_mode == 1) ? RGB565(217, 119, 6) : RGB565(37, 99, 235);
    uint16_t mode_bg = (chat_mode == 1) ? RGB565(120, 53, 15) : RGB565(30, 58, 138);
    draw_box(218, 2, 48, 17, mode_border, mode_bg);
    os_SetDrawFGColor(RGB565(255, 255, 255));
    os_SetDrawBGColor(mode_bg);
    os_FontDrawText((chat_mode == 1) ? "(STEP)" : "(STE)", 221, 5);

    /* Sharp rectangular Alpha badge */
    uint16_t a_border = alpha_lock ? RGB565(217, 119, 6) : RGB565(75, 85, 99);
    uint16_t a_bg = alpha_lock ? RGB565(120, 53, 15) : RGB565(31, 41, 55);
    draw_box(270, 2, 42, 17, a_border, a_bg);
    os_SetDrawFGColor(alpha_lock ? RGB565(254, 243, 199) : RGB565(156, 163, 175));
    os_SetDrawBGColor(a_bg);
    os_FontDrawText(alpha_lock ? "(A)" : "(a)", 281, 5);
}

static void draw_chat_viewport(void) {
    fill_rect(0, 22, LCD_WIDTH, 162, C_BG);

    int start = 0;
    if (chat_line_count > VISIBLE_CHAT_LINES) {
        int max_scroll = (int)chat_line_count - VISIBLE_CHAT_LINES;
        if (chat_scroll_offset > max_scroll) chat_scroll_offset = (int16_t)max_scroll;
        if (chat_scroll_offset < 0) chat_scroll_offset = 0;
        start = max_scroll - chat_scroll_offset;
    } else {
        chat_scroll_offset = 0;
    }
    int y = 26;
    for (int i = start; i < chat_line_count && y < 182; ++i) {
        ChatLine *cl = &chat_history[i];
        if (cl->is_divider) {
            fill_rect(8, y + 5, 304, 1, C_BORDER_LIGHT);
            y += 8;
            continue;
        }

        if (cl->guide_color != 0) {
            fill_rect(8, y, 2, 12, cl->guide_color);
        }

        if (cl->is_cas_box) {
            int x = cl->indent < 30 ? 30 : cl->indent;
            const char *p = cl->text;
            int bytes;
            os_SetDrawFGColor(C_BLUE_ACCENT);
            os_SetDrawBGColor(C_BG);
            while (*p) {
                int w = math_glyph(p, &bytes, 0, 0, false);
                if (x + w > 312) break;
                math_glyph(p, &bytes, x, y + 1, true);
                x += w;
                p += bytes;
            }
            if (cl->fraction_width) fill_rect(30, y + 12, cl->fraction_width, 1, C_BLUE_ACCENT);
        } else {
            os_SetDrawFGColor(cl->text_color);
            os_SetDrawBGColor(C_BG);
            os_FontDrawText(cl->text, cl->indent, y);
        }
        y += 14;
    }
}

static void draw_input_box(void) {
    draw_box(6, 183, 308, 23, C_BORDER_DARK, C_BG);

    os_SetDrawFGColor(C_BLUE_ACCENT);
    os_SetDrawBGColor(C_BG);
    os_FontDrawText(">", 14, 189);

    os_SetDrawFGColor(C_TXT_BLACK);
    if (input_cursor > input_len) input_cursor = input_len;
    const char *start_ptr = input_buf;
    char prefix_buf[INPUT_CAPACITY];
    memcpy(prefix_buf, input_buf, input_cursor);
    prefix_buf[input_cursor] = '\0';
    int start_off = 0;
    while (start_off < input_cursor && (int)os_FontGetWidth(prefix_buf + start_off) > 272) {
        ++start_off;
    }
    start_ptr = input_buf + start_off;
    os_FontDrawText(start_ptr, 26, 189);

    int text_pixel_width = (int)os_FontGetWidth(prefix_buf + start_off);
    int cursor_x = 26 + text_pixel_width + 1;
    if (cursor_x > 310) cursor_x = 310;
    fill_rect(cursor_x, 187, 1, 15, C_BLUE_ACCENT);
}

static void draw_softkey_dock(void) {
    static const char *f_tags[STAGE3_AUTOCOMPLETE_SLOTS] = {"F1:Y=", "F2:WIN", "F3:ZM", "F4:TR", "F5:GR"};
    int tab_y = 209;
    int tab_h = 29;

    for (int i = 0; i < STAGE3_AUTOCOMPLETE_SLOTS; ++i) {
        int x = 6 + i * 62;
        int w = 60;

        /* Outer Tab Box */
        draw_box(x, tab_y, w, tab_h, C_BORDER_DARK, C_BG);

        /* MathPrint Dark Tab Header (y = 210..222, 13px high) */
        fill_rect(x + 1, tab_y + 1, w - 2, 13, RGB565(30, 41, 59));
        fill_rect(x + 1, tab_y + 14, w - 2, 1, C_BORDER_DARK); /* Hairline */

        /* Centered Tag in Tab Header */
        int tag_w = (int)os_FontGetWidth(f_tags[i]);
        int tag_x = x + (w - tag_w) / 2;
        os_SetDrawFGColor(RGB565(241, 245, 249));
        os_SetDrawBGColor(RGB565(30, 41, 59));
        os_FontDrawText(f_tags[i], tag_x, tab_y + 2);

        /* Autocomplete Word, CAS Quick-Bar, or Sample Prompt in White Body */
        char word_buf[8] = "---";
        if (quick_bar_page > 0) {
            strncpy(word_buf, cas_bar_labels[quick_bar_page - 1][i], sizeof(word_buf) - 1);
            word_buf[sizeof(word_buf) - 1] = '\0';
        } else if (show_sample_prompts) {
            strncpy(word_buf, sample_prompt_labels[i], sizeof(word_buf) - 1);
            word_buf[sizeof(word_buf) - 1] = '\0';
        } else {
            uint16_t w_idx = current_suggestions[i];
            if (w_idx != NO_SUGGESTION_INDEX) {
                char full_word[16];
                stage3_autocomplete_get_word(w_idx, full_word, sizeof(full_word));
                int wl = 0;
                while (full_word[wl] && wl < 5) {
                    char c = full_word[wl];
                    if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
                    word_buf[wl] = c;
                    wl++;
                }
                word_buf[wl] = '\0';
            }
        }

        int word_w = (int)os_FontGetWidth(word_buf);
        int word_x = x + (w - word_w) / 2;
        os_SetDrawFGColor(C_TXT_BLACK);
        os_SetDrawBGColor(C_BG);
        os_FontDrawText(word_buf, word_x, tab_y + 16);
    }
}

static void redraw_full_screen(void) {
    draw_header_bar();
    draw_chat_viewport();
    draw_input_box();
    draw_softkey_dock();
}

void stage3_redraw_screen_after_cas_overlay(void) { redraw_full_screen(); }

static void update_autocomplete(void) {
    if (show_sample_prompts) {
        draw_softkey_dock();
        return;
    }
    char prefix[16];
    char prev_word[16];
    prefix[0] = '\0';
    prev_word[0] = '\0';

    int i = (int)input_len - 1;
    while (i >= 0 && input_buf[i] != ' ') --i;

    int p_len = (int)input_len - 1 - i;
    if (p_len > 0 && p_len < 15) {
        memcpy(prefix, input_buf + i + 1, p_len);
        prefix[p_len] = '\0';
    }

    int j = i - 1;
    while (j >= 0 && input_buf[j] == ' ') --j;
    int k = j;
    while (k >= 0 && input_buf[k] != ' ') --k;
    int pw_len = j - k;
    if (pw_len > 0 && pw_len < 15) {
        memcpy(prev_word, input_buf + k + 1, pw_len);
        prev_word[pw_len] = '\0';
    }

    stage3_autocomplete_query(prefix, prev_word, current_suggestions);
    draw_softkey_dock();
}

static void input_buf_insert_char(char ch) {
    if (input_len + 1 >= INPUT_CAPACITY) return;
    if (input_cursor > input_len) input_cursor = input_len;
    memmove(input_buf + input_cursor + 1, input_buf + input_cursor, input_len - input_cursor + 1);
    input_buf[input_cursor++] = ch;
    input_len++;
}

static void insert_suggestion(uint8_t slot) {
    if (slot >= STAGE3_AUTOCOMPLETE_SLOTS) return;
    if (quick_bar_page > 0) {
        const char *pfx = cas_bar_inserts[quick_bar_page - 1][slot];
        show_sample_prompts = false;
        if (quick_bar_page == 1) {
            input_len = 0;
            for (int k = 0; pfx[k] && input_len + 1 < INPUT_CAPACITY; ++k) {
                input_buf[input_len++] = pfx[k];
            }
            input_buf[input_len] = '\0';
            input_cursor = input_len;
        } else {
            for (int k = 0; pfx[k]; ++k) {
                input_buf_insert_char(pfx[k]);
            }
        }
        quick_bar_page = 0;
        draw_input_box();
        update_autocomplete();
        return;
    }
    if (show_sample_prompts) {
        const char *sample = sample_prompt_texts[slot];
        input_len = 0;
        for (int k = 0; sample[k] && input_len + 1 < INPUT_CAPACITY; ++k) {
            input_buf[input_len++] = sample[k];
        }
        input_buf[input_len] = '\0';
        input_cursor = input_len;
        show_sample_prompts = false;
        draw_input_box();
        update_autocomplete();
        return;
    }
    uint16_t w_idx = current_suggestions[slot];
    if (w_idx == NO_SUGGESTION_INDEX) return;

    char word[16];
    stage3_autocomplete_get_word(w_idx, word, sizeof(word));

    int i = (int)input_len - 1;
    while (i >= 0 && input_buf[i] != ' ') --i;
    input_len = (uint8_t)(i + 1);

    for (int k = 0; word[k] && input_len + 2 < INPUT_CAPACITY; ++k) {
        input_buf[input_len++] = word[k];
    }
    if (input_len + 1 < INPUT_CAPACITY) {
        input_buf[input_len++] = ' ';
    }
    input_buf[input_len] = '\0';
    input_cursor = input_len;

    draw_input_box();
    update_autocomplete();
}

static int alpha_for_key(uint8_t key) {
    switch (key) {
        case 0x0B: return 'w'; case 0x0C: return 'r'; case 0x0D: return 'm'; case 0x0E: return 'h';
        case 0x12: return 'v'; case 0x13: return 'q'; case 0x14: return 'l'; case 0x15: return 'g';
        case 0x1A: return 'z'; case 0x1B: return 'u'; case 0x1C: return 'p'; case 0x1D: return 'k';
        case 0x1E: return 'f'; case 0x1F: return 'c'; case 0x22: return 'y'; case 0x23: return 't';
        case 0x24: return 'o'; case 0x25: return 'j'; case 0x26: return 'e'; case 0x27: return 'b';
        case 0x2A: return 'x'; case 0x2B: return 's'; case 0x2C: return 'n'; case 0x2D: return 'i';
        case 0x2E: return 'd'; case 0x2F: return 'a';
        default: return 0;
    }
}

static void append_live_reply_text(const char *piece) {
    if (chat_line_count == 0 || !piece || !piece[0]) return;
    ChatLine *cl = &chat_history[chat_line_count - 1];
    int cur_l = (int)strlen(cl->text);
    const char *p = piece;
    if (cur_l == 3 && strcmp(cl->text, "...") == 0) {
        cur_l = 0;
        cl->text[0] = '\0';
        if (*p == ' ') ++p;
    }
    int pl = (int)strlen(p);
    if (pl == 0) return;

    if (!cl->is_cas_box && cur_l + pl < CHAT_LINE_MAX_LEN) {
        char trial[CHAT_LINE_MAX_LEN];
        memcpy(trial, cl->text, cur_l);
        memcpy(trial + cur_l, p, pl);
        trial[cur_l + pl] = '\0';
        if ((int)os_FontGetWidth(trial) <= MAX_CHAT_LINE_PX) {
            memcpy(cl->text, trial, cur_l + pl + 1);
            return;
        }
    }
    if (*p == ' ') ++p;
    if (*p) {
        push_text_rows(p, C_TXT_BLACK, C_BLUE_ACCENT);
    }
}

/* Allowed tokens inside <calc>...</calc>: arithmetic, </calc>, CAS functions, Calc II, & chaining. */
static const uint16_t calc_allowed_tokens[] = {
    7, 11, 13, 15, 18, 19, 23, 25, 28, 29, 30, 32, 35, 37, 41, 42,
    44, 45, 46, 47, 50, 51, 52, 53, 59, 63, 66, 71, 72, 73, 80, 82,
    83, 88, 89, 90, 93, 95, 117, 123, 125, 138, 169, 171, 182, 186, 197, 202,
    203, 205, 206, 209, 214, 230, 231, 233, 234, 236, 240, 250, 260, 300, 314, 320,
    327, 342, 355, 399, 423, 433, 442, 463, 474, 483, 487, 489, 525, 626, 658, 675,
    687, 697, 730, 909, 915, 919, 929, 930, 931, 932, 933, 934, 935, 936, 937, 938,
    939, 940, 941, 942, 944, 945, 946, 947, 948, 949, 950, 951, 952, 953, 957, 959,
    962, 963, 966, 969, 971, 975, 978, 980, 981, 982, 983, 984, 985, 986, 987, 988,
    989, 990, 992, 995, 996, 997, 998, 1000, 1001, 1003, 1004, 1006, 1010, 1011, 1012, 1014,
    1016, 1017
};

static uint16_t char_to_s3tkn_id(char ch) {
    switch (ch) {
        case '0': return 982;
        case '1': return 985;
        case '2': return 983;
        case '3': return 986;
        case '4': return 988;
        case '5': return 996;
        case '6': return 992;
        case '7': return 989;
        case '8': return 984;
        case '9': return 1001;
        case '-': return 981;
        default: return TOK_SPACE;
    }
}

static int32_t gen_logits[STAGE3_MODEL_VOCAB];
enum { CALC_RETRY_LIMIT = 2 };
#define CALC_ALLOWED_COUNT (sizeof(calc_allowed_tokens) / sizeof(calc_allowed_tokens[0]))

/* The subset is sorted by token ID, so ties match the greedy decoder. */
static void rank_calc_starts(uint16_t ranked[CALC_RETRY_LIMIT + 1]) {
    for (size_t i = 0; i <= CALC_RETRY_LIMIT; ++i) ranked[i] = UINT16_MAX;
    for (size_t i = 0; i < CALC_ALLOWED_COUNT; ++i) {
        uint16_t token = calc_allowed_tokens[i];
        for (size_t j = 0; j <= CALC_RETRY_LIMIT; ++j) {
            if (ranked[j] == UINT16_MAX || gen_logits[token] > gen_logits[ranked[j]]) {
                for (size_t k = CALC_RETRY_LIMIT; k > j; --k) ranked[k] = ranked[k - 1];
                ranked[j] = token;
                break;
            }
        }
    }
}

static const char *normalize_nl_cas_prompt(const char *in, char *out, size_t max_out) {
    static const char *const lead_strip[] = {"find the ", "find ", "compute the ", "compute ", "what is the ", "what is ", "calculate the ", "calculate ", "evaluate "};
    static const struct { const char *pfx; const char *cmd; } map[] = {
        {"determinant of ", "det "}, {"eigenvalues of ", "eig "}, {"matrix inverse of ", "inv "}, {"inverse of ", "inv "},
        {"reduced row echelon form of ", "rref "}, {"rref of ", "rref "}, {"rank of matrix ", "rank "}, {"rank of ", "rank "},
        {"null space basis of ", "null "}, {"null space of ", "null "}, {"row space basis of ", "rowspace "}, {"row space of ", "rowspace "},
        {"column space basis of ", "colspace "}, {"column space of ", "colspace "}, {"transpose of ", "trans "}, {"trace of ", "trace "},
        {"characteristic polynomial of ", "charpoly "}, {"differentiate ", "diff "}, {"derivative of ", "diff "},
        {"d/dx of ", "diff "},
        {"factorize ", "factor "}, {"factorise ", "factor "}, {"multiply out ", "expand "},
    };
    const char *p = in;
    for (size_t i = 0; i < sizeof(lead_strip) / sizeof(lead_strip[0]); ++i) {
        size_t l = strlen(lead_strip[i]);
        if (strncasecmp(p, lead_strip[i], l) == 0) { p += l; break; }
    }
    const char *cmd = "";
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); ++i) {
        size_t l = strlen(map[i].pfx);
        if (strncasecmp(p, map[i].pfx, l) == 0) { p += l; cmd = map[i].cmd; break; }
    }
    if (p == in) return in;
    snprintf(out, max_out, "%s%s", cmd, p);
    size_t n = strlen(out);
    while (n > 0 && (out[n - 1] == '?' || out[n - 1] == '.' || out[n - 1] == ' ')) out[--n] = '\0';
    return out;
}

/* One model step takes seconds on the calculator. Every loop that feeds many tokens through the
   model must call this: without it the screen stops changing and [CLEAR] is ignored, which looks
   like a frozen calculator (seen on 2026-12-04 while feeding a long CAS result back to the model).
   Returns true when the user pressed CLEAR to cancel. */
static bool generation_stage_was_cancelled(int stage_steps_done, int stage_steps_total) {
    if (os_GetCSC() == sk_Clear) return true;
    draw_spinner_and_progress(stage_steps_done, stage_steps_total > 0 ? stage_steps_total : 1);
    return false;
}

/* A text result longer than this is the final answer. STE and STEP modes show it and end the turn
   instead of feeding every token back through the model. */
#define RESULT_TOKENS_FED_TO_MODEL_LIMIT 16

static void repair_calc_command(char *expr, size_t cap) {
    if (!expr || cap == 0) return;
    char *p = expr;
    while (*p == ' ') ++p;
    if (p[0] == 'f' && p[1] == ' ') {
        size_t tail_len = strlen(p);
        size_t prefix_len = (size_t)(p - expr);
        if (prefix_len + tail_len + 2 <= cap) {
            memmove(p + 1, p, tail_len + 1);
            *p = 'p';
        }
    }
}

static void run_generation_turn(const uint16_t *prompt_tokens, uint16_t prompt_len,
                                uint16_t *out_tokens, uint16_t max_out_tokens,
                                uint16_t *out_count, uint32_t *logits_hash_out,
                                bool live_ui) {
    *out_count = 0;

    int gen_limit = (live_ui && !deep_chain) ? 24 : MAX_GEN_STEPS;
    int max_calc_hops = deep_chain ? 4 : 2;

    /* Keep STE/STEP attention short (<=40 KV entries) and avoid context-wrap replay mid-turn. */
    if (live_ui && ((uint32_t)model_state.history_length + prompt_len + gen_limit >= STAGE3_MODEL_CONTEXT ||
                    model_state.history_length > 40)) {
        stage3_model_reset(&model_io, &model_state);
    }

    if (live_ui) {
        draw_spinner_and_progress(0, prompt_len + gen_limit);
    }

    for (uint16_t i = 0; i < prompt_len; ++i) {
        if (os_GetCSC() == sk_Clear) {
            if (live_ui) {
                append_live_reply_text("[Cancelled]");
                draw_chat_viewport();
                clear_spinner_and_progress();
            }
            *logits_hash_out = 0;
            return;
        }
        if (live_ui) {
            draw_spinner_and_progress(i, prompt_len + gen_limit);
        }
        if (i + 1 < prompt_len) {
            /* only the last prompt token's logits are used */
            stage3_model_feed(&model_io, &model_state, prompt_tokens[i], gen_logits);
        } else {
            stage3_model_step(&model_io, &model_state, prompt_tokens[i], gen_logits);
        }
    }

    uint32_t logit_hash = 0x811C9DC5u;
    bool in_calc = false;
    int calc_hops = 0;
    char calc_expr[96];
    uint8_t calc_expr_len = 0;
    uint8_t preview_rows = 1;
    uint16_t retry_history[STAGE3_MODEL_CONTEXT];
    uint16_t retry_history_len = 0;
    uint16_t retry_out_count = 0;
    uint16_t ranked_starts[CALC_RETRY_LIMIT + 1];
    uint8_t retry_attempt = 0;
    uint16_t forced_token = UINT16_MAX;

    for (int step = 0; step < gen_limit && *out_count < max_out_tokens; ++step) {
        uint8_t k = os_GetCSC(); /* Yield to OS event handler */
        if (k == sk_Clear) {
            break; /* Allow user to cancel turn with CLEAR */
        }
        if (live_ui) {
            draw_spinner_and_progress(prompt_len + step + 1, prompt_len + gen_limit);
        }

        int32_t best_logit = gen_logits[0];
        uint16_t best_token = 0;
        for (uint16_t tok = 1; tok < STAGE3_MODEL_VOCAB; ++tok) {
            if (gen_logits[tok] > best_logit) {
                best_logit = gen_logits[tok];
                best_token = tok;
            }
        }

        if (!live_ui) {
            for (uint16_t tok = 0; tok < STAGE3_MODEL_VOCAB; ++tok) {
                uint32_t val = (uint32_t)gen_logits[tok];
                logit_hash = (logit_hash ^ (val & 0xFF)) * 0x01000193u;
                logit_hash = (logit_hash ^ ((val >> 8) & 0xFF)) * 0x01000193u;
                logit_hash = (logit_hash ^ ((val >> 16) & 0xFF)) * 0x01000193u;
                logit_hash = (logit_hash ^ ((val >> 24) & 0xFF)) * 0x01000193u;
            }
        }

        if (forced_token != UINT16_MAX) {
            best_token = forced_token;
            forced_token = UINT16_MAX;
        }

        if (best_token == TOK_END) {
            break;
        }

        out_tokens[(*out_count)++] = best_token;

        if (best_token == TOK_CALC_OPEN) {
            in_calc = true;
            calc_expr_len = 0;
            calc_expr[0] = '\0';
            if (live_ui) {
                preview_rows = 1;
                if (chat_line_count > 0 &&
                    (chat_history[chat_line_count - 1].text[0] == '\0' ||
                     strcmp(chat_history[chat_line_count - 1].text, "...") == 0)) {
                    chat_history[chat_line_count - 1].text[0] = '\0';
                    chat_history[chat_line_count - 1].is_cas_box = true;
                } else {
                    push_raw_chat_line("", C_BLUE_ACCENT, C_BLUE_ACCENT, 15, false, true);
                }
                draw_chat_viewport();
                stage3_model_step_subset(&model_io, &model_state, best_token, gen_logits,
                                         calc_allowed_tokens,
                                         CALC_ALLOWED_COUNT);
                retry_out_count = *out_count;
                retry_history_len = model_state.history_length;
                memcpy(retry_history, model_state.token_history,
                       retry_history_len * sizeof(retry_history[0]));
                retry_attempt = 0;
                rank_calc_starts(ranked_starts);
            } else {
                stage3_model_step(&model_io, &model_state, best_token, gen_logits);
            }
        } else if (best_token == TOK_CALC_CLOSE && in_calc) {
            in_calc = false;
            if (live_ui) {
                chat_line_count -= preview_rows - 1;
                preview_rows = 1;
            }
            calc_expr[calc_expr_len] = '\0';
            repair_calc_command(calc_expr, sizeof(calc_expr));

            int32_t calc_res = 0;
            if (stage3_eval_calc_expression(calc_expr, &calc_res)) {
                char res_str[16];
                int r_len = 0;
                if (calc_res < 0) {
                    res_str[r_len++] = '-';
                    calc_res = -calc_res;
                }
                char temp[12];
                int t_len = 0;
                if (calc_res == 0) temp[t_len++] = '0';
                while (calc_res > 0) {
                    temp[t_len++] = (char)('0' + (calc_res % 10));
                    calc_res /= 10;
                }
                while (t_len > 0) res_str[r_len++] = temp[--t_len];
                res_str[r_len] = '\0';

                /* Feed </calc> first, then TOK_SPACE, optional "x=" for solve, then digits. */
                stage3_model_feed(&model_io, &model_state, best_token, gen_logits);

                const char *ce_trim = calc_expr;
                while (*ce_trim == ' ') ++ce_trim;
                bool is_solve = (strncmp(ce_trim, "solve ", 6) == 0);

                if (*out_count < max_out_tokens) {
                    out_tokens[(*out_count)++] = TOK_SPACE;
                }
                if (r_len > 0 || is_solve) {
                    stage3_model_feed(&model_io, &model_state, TOK_SPACE, gen_logits);
                } else {
                    stage3_model_step(&model_io, &model_state, TOK_SPACE, gen_logits);
                }

                if (is_solve) {
                    stage3_model_feed(&model_io, &model_state, 962, gen_logits); /* 'x' */
                    if (r_len > 0) {
                        stage3_model_feed(&model_io, &model_state, 1006, gen_logits); /* '=' */
                    } else {
                        stage3_model_step(&model_io, &model_state, 1006, gen_logits);
                    }
                }

                if (live_ui) {
                    ++calc_hops;
                    if (chat_line_count > 0 && chat_history[chat_line_count - 1].is_cas_box) {
                        char line[CHAT_LINE_MAX_LEN];
                        snprintf(line, sizeof(line),
                                 is_solve ? "%s -> x=%s" : "%s = %s", calc_expr, res_str);
                        --chat_line_count;
                        push_math_result(line);
                    }
                    draw_chat_viewport();
                    if (calc_hops >= max_calc_hops) {
                        break;
                    }
                }

                for (int c_idx = 0; c_idx < r_len; ++c_idx) {
                    uint16_t d_tok = char_to_s3tkn_id(res_str[c_idx]);
                    if (*out_count < max_out_tokens) {
                        out_tokens[(*out_count)++] = d_tok;
                    }
                    if (c_idx + 1 < r_len) {
                        stage3_model_feed(&model_io, &model_state, d_tok, gen_logits);
                    } else {
                        stage3_model_step(&model_io, &model_state, d_tok, gen_logits);
                    }
                }
                if (live_ui) {
                    int32_t nl = gen_logits[0];
                    uint16_t nt = 0;
                    for (uint16_t tok = 1; tok < STAGE3_MODEL_VOCAB; ++tok) {
                        if (gen_logits[tok] > nl) { nl = gen_logits[tok]; nt = tok; }
                    }
                    if (nt != TOK_CALC_OPEN) break;
                }
            } else {
                static char text_res[240];
                char step_expr[96];
                const char *eval_in = calc_expr;
                if (chat_mode == 1 && strncmp(calc_expr, "step ", 5) != 0) {
                    snprintf(step_expr, sizeof(step_expr), "step %s", calc_expr);
                    eval_in = step_expr;
                }
                if (stage3_eval_calc_text(eval_in, text_res, sizeof(text_res))) {
                    if (live_ui) ++calc_hops;
                    if (live_ui && chat_line_count > 0 && chat_history[chat_line_count - 1].is_cas_box) {
                        --chat_line_count;
                        push_tool_text(text_res, false);
                        draw_chat_viewport();
                    }
                    static uint16_t res_toks[48];
                    uint8_t r_cnt = stage3_bpe_encode(text_res, (uint8_t)strlen(text_res), res_toks, 48);
                    if (live_ui && r_cnt > RESULT_TOKENS_FED_TO_MODEL_LIMIT) {
                        break;
                    }
                    stage3_model_feed(&model_io, &model_state, best_token, gen_logits);
                    if (*out_count < max_out_tokens) {
                        out_tokens[(*out_count)++] = TOK_SPACE;
                    }
                    if (r_cnt > 0) {
                        stage3_model_feed(&model_io, &model_state, TOK_SPACE, gen_logits);
                        for (uint8_t rk = 0; rk < r_cnt; ++rk) {
                            if (live_ui && generation_stage_was_cancelled(rk, r_cnt)) goto generation_cancelled;
                            if (*out_count < max_out_tokens) {
                                out_tokens[(*out_count)++] = res_toks[rk];
                            }
                            if (rk + 1 < r_cnt) {
                                stage3_model_feed(&model_io, &model_state, res_toks[rk], gen_logits);
                            } else {
                                stage3_model_step(&model_io, &model_state, res_toks[rk], gen_logits);
                            }
                        }
                    } else {
                        stage3_model_step(&model_io, &model_state, TOK_SPACE, gen_logits);
                    }
                    if (live_ui && calc_hops < max_calc_hops) {
                        int32_t nl = gen_logits[0];
                        uint16_t nt = 0;
                        for (uint16_t tok = 1; tok < STAGE3_MODEL_VOCAB; ++tok) {
                            if (gen_logits[tok] > nl) { nl = gen_logits[tok]; nt = tok; }
                        }
                        if (nt != TOK_CALC_OPEN) break;
                        in_calc = false;
                        calc_expr_len = 0;
                        continue;
                    }
                    break;
                }
                if (live_ui && retry_attempt < CALC_RETRY_LIMIT) {
                    forced_token = ranked_starts[++retry_attempt];
                    stage3_model_reset(&model_io, &model_state);
                    for (uint16_t k = 0; k < retry_history_len; ++k) {
                        if (generation_stage_was_cancelled(k, retry_history_len)) goto generation_cancelled;
                        stage3_model_feed(&model_io, &model_state, retry_history[k], gen_logits);
                    }
                    *out_count = retry_out_count;
                    in_calc = true;
                    calc_expr_len = 0;
                    calc_expr[0] = '\0';
                    if (chat_line_count > 0 && chat_history[chat_line_count - 1].is_cas_box) {
                        chat_history[chat_line_count - 1].text[0] = '\0';
                    }
                    continue;
                }
                if (live_ui && chat_line_count > 0 && chat_history[chat_line_count - 1].is_cas_box) {
                    char line[CHAT_LINE_MAX_LEN];
                    snprintf(line, sizeof(line), "%s = ERR", calc_expr);
                    --chat_line_count;
                    push_math_result(line);
                    draw_chat_viewport();
                }
                break;
            }
        } else {
            char piece[TOKEN_PIECE_MAX];
            decode_token_to_text(best_token, piece, sizeof(piece));
            if (in_calc) {
                for (uint8_t p = 0; piece[p] && calc_expr_len + 1 < sizeof(calc_expr); ++p) {
                    calc_expr[calc_expr_len++] = piece[p];
                }
                if (live_ui && chat_line_count > 0 && chat_history[chat_line_count - 1].is_cas_box) {
                    calc_expr[calc_expr_len] = 0;
                    if (calc_expr_len) {
                        chat_line_count -= preview_rows;
                        preview_rows = push_math_rows(calc_expr);
                    }
                    draw_chat_viewport();
                }
            } else if (live_ui && best_token != TOK_CALC_CLOSE) {
                append_live_reply_text(piece);
                draw_chat_viewport();
            }
            if (live_ui && in_calc) {
                stage3_model_step_subset(&model_io, &model_state, best_token, gen_logits,
                                         calc_allowed_tokens,
                                         CALC_ALLOWED_COUNT);
            } else {
                stage3_model_step(&model_io, &model_state, best_token, gen_logits);
            }
        }
    }
generation_cancelled:
    if (live_ui && chat_line_count > 0 &&
        (chat_history[chat_line_count - 1].text[0] == '\0' ||
         strcmp(chat_history[chat_line_count - 1].text, "...") == 0)) {
        chat_line_count--;
        draw_chat_viewport();
    }
    *logits_hash_out = logit_hash;

    if (live_ui) {
        clear_spinner_and_progress();
    }
}

int main(void) {
    chat_line_count = 0;

    bool archive_ok = stage3_archive_loader_init(&model_io);
    bool model_ok = archive_ok && (stage3_model_init(&model_io, &model_state) == STAGE3_MODEL_OK);
    stage3_autocomplete_init();
    find_archived_appvar_payload(PIECE_TABLE_APPVAR, &tokenizer_bytes);
    if (tokenizer_bytes) {
        stage3_bpe_set_table(tokenizer_bytes);
    }
    model_ready = model_ok;


    /* Native LCD Graphics Init */
    os_ClrLCDFull();
    os_FontSelect(os_SmallFont);

    add_chat_entry("ECLIPSE", C_BLUE_ACCENT, C_BLUE_ACCENT, "Ready", C_TXT_BLACK, false);

    input_buf[0] = '\0';
    input_len = 0;

    redraw_full_screen();
    update_autocomplete();

    bool running = true;
    while (running) {
        uint8_t key = os_GetCSC();
        if (!key) continue;

        if (key == sk_Clear) {
            if (input_len > 0) {
                input_len = 0;
                input_cursor = 0;
                input_buf[0] = '\0';
                draw_input_box();
                update_autocomplete();
            } else {
                running = false;
            }
        } else if (key == sk_Stat) {
            chat_line_count = 0;
            chat_scroll_offset = 0;
            if (model_ready) stage3_model_reset(&model_io, &model_state);
            add_chat_entry("ECLIPSE", C_BLUE_ACCENT, C_BLUE_ACCENT,
                           "New chat. Context reset.", C_TXT_BLACK, false);
            draw_chat_viewport();
            if (input_len == 0) {
                show_sample_prompts = true;
                update_autocomplete();
            }
        } else if (key == sk_Mode) {
            chat_mode = (uint8_t)((chat_mode + 1) % 2);
            draw_header_bar();
        } else if (key == sk_2nd) {
            deep_chain = !deep_chain;
            draw_header_bar();
        } else if (!alpha_lock && key == sk_Apps) {
            quick_bar_page = (uint8_t)((quick_bar_page + 1) % 5);
            draw_softkey_dock();
        } else if (!alpha_lock && key == sk_Prgm) {
            if (last_prompt_buf[0]) {
                strncpy(input_buf, last_prompt_buf, INPUT_CAPACITY - 1);
                input_buf[INPUT_CAPACITY - 1] = '\0';
                input_len = (uint8_t)strlen(input_buf);
                input_cursor = input_len;
                show_sample_prompts = false;
                draw_input_box();
                update_autocomplete();
            }
        } else if (key == sk_Left) {
            if (input_cursor > 0) {
                --input_cursor;
                draw_input_box();
            }
        } else if (key == sk_Right) {
            if (input_cursor < input_len) {
                ++input_cursor;
                draw_input_box();
            }
        } else if (key == sk_Alpha) {
            alpha_lock = !alpha_lock;
            draw_header_bar();
            draw_input_box();
        } else if (key == sk_Del) {
            if (show_sample_prompts) {
                show_sample_prompts = false;
                update_autocomplete();
            }
            if (input_cursor > 0 && input_len > 0) {
                memmove(input_buf + input_cursor - 1, input_buf + input_cursor, input_len - input_cursor + 1);
                --input_cursor;
                --input_len;
                draw_input_box();
                update_autocomplete();
            }
        } else if (key == sk_Up) {
            if (chat_line_count > VISIBLE_CHAT_LINES) {
                int16_t max_scroll = (int16_t)(chat_line_count - VISIBLE_CHAT_LINES);
                if (chat_scroll_offset < max_scroll) {
                    chat_scroll_offset++;
                    draw_chat_viewport();
                }
            }
        } else if (key == sk_Down) {
            if (chat_scroll_offset > 0) {
                chat_scroll_offset--;
                draw_chat_viewport();
            }
        } else if (key == sk_Yequ) {
            insert_suggestion(0);
        } else if (key == sk_Window) {
            insert_suggestion(1);
        } else if (key == sk_Zoom) {
            insert_suggestion(2);
        } else if (key == sk_Trace) {
            insert_suggestion(3);
        } else if (key == sk_Graph) {
            insert_suggestion(4);
        } else if (key == sk_Enter) {
            if (input_len > 0) {
                memcpy(last_prompt_buf, input_buf, input_len + 1);
                add_chat_entry("You", C_GREEN_ACCENT, C_GREEN_ACCENT, input_buf, C_TXT_BLACK, false);
                draw_chat_viewport();

                const char *raw_in = input_buf;
                while (*raw_in == ' ') ++raw_in;
                char norm_in[INPUT_CAPACITY + 16];
                const char *trim_in = normalize_nl_cas_prompt(raw_in, norm_in, sizeof(norm_in));
                int32_t fast_val = 0;
                char fast_text[240];
                char cas_box[242];
                char step_in[INPUT_CAPACITY + 8];
                const char *text_in = trim_in;
                if (chat_mode == 1 && strncmp(trim_in, "step ", 5) != 0) {
                    snprintf(step_in, sizeof(step_in), "step %s", trim_in);
                    text_in = step_in;
                }
                bool is_solve = strncmp(trim_in, "solve ", 6) == 0;
                bool is_text_first = is_solve;
                bool solved_text = is_text_first && stage3_eval_calc_text(text_in, fast_text, sizeof(fast_text));
                if (!solved_text && stage3_eval_calc_expression(trim_in, &fast_val)) {
                    snprintf(cas_box, sizeof(cas_box), is_solve ? "x=%ld" : "= %ld",
                             (long)fast_val);
                    add_chat_entry("ECLIPSE", C_BLUE_ACCENT, C_BLUE_ACCENT, cas_box, C_BLUE_ACCENT, true);
                } else if (solved_text || (!is_text_first && stage3_eval_calc_text(text_in, fast_text, sizeof(fast_text)))) {
                    add_chat_entry("ECLIPSE", C_BLUE_ACCENT, C_BLUE_ACCENT, "", C_BLUE_ACCENT, false);
                    push_tool_text(fast_text, is_solve);
                } else if (model_ready) {
                    static uint16_t prompt[128];
                    uint16_t p_cnt = 0;
                    prompt[p_cnt++] = TOK_STE;
                    prompt[p_cnt++] = TOK_USER;

                    static uint16_t user_toks[124];
                    uint8_t u_cnt = stage3_bpe_encode(input_buf, input_len, user_toks, 124);
                    for (uint8_t k = 0; k < u_cnt && p_cnt + 2 < 128; ++k) {
                        prompt[p_cnt++] = user_toks[k];
                    }
                    if (u_cnt >= 124) {
                        add_chat_entry("System", C_AMBER_ACCENT, C_AMBER_ACCENT,
                                       "Prompt truncated to 124 tokens.", C_TXT_MUTED, false);
                    }
                    prompt[p_cnt++] = TOK_BOT;

                    add_chat_entry("ECLIPSE", C_BLUE_ACCENT, C_BLUE_ACCENT, "...", C_TXT_BLACK, false);
                    draw_chat_viewport();

                    static uint16_t reply_tokens[48];
                    uint16_t reply_count = 0;
                    uint32_t log_h = 0;
                    run_generation_turn(prompt, p_cnt, reply_tokens, 48, &reply_count, &log_h, true);
                } else {
                    add_chat_entry("ECLIPSE", C_BLUE_ACCENT, C_BLUE_ACCENT,
                                   "[Model weights missing in Archive]", C_TXT_MUTED, false);
                }

                input_len = 0;
                input_cursor = 0;
                input_buf[0] = '\0';
                draw_chat_viewport();
                draw_input_box();
                update_autocomplete();
            }
        } else {
            char ch = 0;
            if (alpha_lock) {
                if (key == sk_0) ch = ' ';
                else if (key == sk_DecPnt) ch = '.';
                else ch = (char)alpha_for_key(key);
            } else {
                if (key == sk_0) ch = '0';
                else if (key == sk_1) ch = '1';
                else if (key == sk_2) ch = '2';
                else if (key == sk_3) ch = '3';
                else if (key == sk_4) ch = '4';
                else if (key == sk_5) ch = '5';
                else if (key == sk_6) ch = '6';
                else if (key == sk_7) ch = '7';
                else if (key == sk_8) ch = '8';
                else if (key == sk_9) ch = '9';
                else if (key == sk_DecPnt) ch = '.';
                else if (key == sk_Chs) ch = '-';
                else if (key == sk_GraphVar) ch = 'x';
                else if (key == sk_Power) ch = '^';
                else if (key == sk_Store) ch = '=';
                else if (key == sk_Comma) ch = ',';
                else if (key == sk_Add) ch = '+';
                else if (key == sk_Sub) ch = '-';
                else if (key == sk_Mul) ch = '*';
                else if (key == sk_Div) ch = '/';
                else if (key == sk_LParen) ch = '(';
                else if (key == sk_RParen) ch = ')';
                else if (key == sk_Math) ch = '[';
                else if (key == sk_Recip) ch = ']';
                else if (key == sk_Log) ch = '\'';
                else if (key == sk_Ln) ch = ';';
                else if (key == sk_Sin) ch = '<';
                else if (key == sk_Cos) ch = '>';
            }
            if (ch && input_len + 1 < INPUT_CAPACITY) {
                show_sample_prompts = false;
                input_buf_insert_char(ch);
                draw_input_box();
                update_autocomplete();
            }
        }
    }
    return 0;
}
