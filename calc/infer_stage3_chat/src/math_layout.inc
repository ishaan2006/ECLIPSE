/* Pixel layout only. CAS output and the tokens fed back to the model stay ASCII. */
#define MATH_ROW_WIDTH 274

static int math_glyph(const char *p, int *bytes, int x, int y, bool draw) {
    *bytes = 1;
    if (*p == '*') {
        if (draw) fill_rect(x + 2, y + 5, 2, 2, C_BLUE_ACCENT);
        return 6;
    }
    if (*p == '[' || *p == ']') {
        if (draw) {
            fill_rect(x + (*p == '[' ? 1 : 4), y + 1, 1, 9, C_BLUE_ACCENT);
            fill_rect(x + 1, y + 1, 4, 1, C_BLUE_ACCENT);
            fill_rect(x + 1, y + 9, 4, 1, C_BLUE_ACCENT);
        }
        return 6;
    }
    if (strncmp(p, "sqrt", 4) == 0) {
        *bytes = 4;
        if (draw) {
            fill_rect(x, y + 7, 2, 1, C_BLUE_ACCENT);
            fill_rect(x + 2, y + 8, 1, 2, C_BLUE_ACCENT);
            fill_rect(x + 3, y + 5, 1, 4, C_BLUE_ACCENT);
            fill_rect(x + 4, y + 2, 1, 4, C_BLUE_ACCENT);
            fill_rect(x + 5, y + 1, 4, 1, C_BLUE_ACCENT);
        }
        return 9;
    }
    if (*p == '^' && p[1] >= '0' && p[1] <= '9') {
        static const uint8_t digits[10][5] = {
            {7,5,5,5,7}, {2,6,2,2,7}, {7,1,7,4,7}, {7,1,7,1,7}, {5,5,7,1,1},
            {7,4,7,1,7}, {7,4,7,5,7}, {7,1,1,1,1}, {7,5,7,5,7}, {7,5,7,1,7}
        };
        int n = 1;
        while (p[n] >= '0' && p[n] <= '9') ++n;
        if (n <= 5 && p[n] != '.') {
            if (draw) for (int i = 1; i < n; ++i) {
                const uint8_t *digit = digits[p[i] - '0'];
                for (int row = 0; row < 5; ++row)
                    for (int col = 0; col < 3; ++col)
                        if (digit[row] & (4 >> col))
                            fill_rect(x + 4 * (i-1) + col, y + row, 1, 1, C_BLUE_ACCENT);
            }
            *bytes = n;
            return 4 * (n - 1);
        }
    }
    char glyph[2] = {*p, 0};
    *bytes = 1;
    if (draw) os_FontDrawText(glyph, x, y);
    return os_FontGetWidth(glyph);
}

static int math_width(const char *p) {
    int w = 0, bytes;
    while (*p) {
        w += math_glyph(p, &bytes, 0, 0, false);
        p += bytes;
    }
    return w;
}

/* Continuation rows hang to the right so a wrapped result reads as one expression.
   Matrix rows align under the first inner bracket. Fraction parts do not hang. */
static uint8_t push_math_rows_hanging(const char *p, bool hang) {
    uint8_t rows = 0;
    int hang_px = 0;
    if (hang) {
        const char *q = strncmp(p, "= ", 2) == 0 ? p + 2 : p;
        hang_px = 8;
        if (q[0] == '[' && q[1] == '[') {
            char lead[8];
            int lead_len = (int)(q - p) + 1;
            memcpy(lead, p, lead_len);
            lead[lead_len] = 0;
            hang_px = math_width(lead);
        }
    }
    while (*p) {
        int row_limit = MATH_ROW_WIDTH - (rows ? hang_px : 0);
        int n = 0, w = 0, split = 0, semicolon_split = 0, best_depth = 255, depth = 0;
        while (p[n]) {
            int bytes;
            int width = math_glyph(p + n, &bytes, 0, 0, false);
            if (w + width > row_limit || n + bytes >= CHAT_LINE_MAX_LEN) break;
            char c = p[n];
            if (n && (c == '+' || c == '-' || c == '/' || c == ',') && depth <= best_depth) {
                split = n;
                best_depth = depth;
            }
            if (c == '(' || c == '[') ++depth;
            if ((c == ')' || c == ']') && depth) --depth;
            w += width;
            n += bytes;
            if (c == ';' && !depth) {
                semicolon_split = n;
                if (p[n] == ' ' && w + math_width(" ") <= row_limit) semicolon_split = n + 1;
            }
            if (c == ',' && n >= 2 && ((p[n-2] == ']' && p[n] == '[') ||
                                       (p[n-2] == ')' && p[n] == '('))) {
                split = n;
                break;
            }
        }
        /* Prefer ending a row after ";" so separate results (Q;R, U;T;d) stay whole. */
        if (p[n] && semicolon_split) n = semicolon_split;
        else if (p[n] && split) n = split;
        char row[CHAT_LINE_MAX_LEN];
        memcpy(row, p, n);
        row[n] = 0;
        push_raw_chat_line(row, C_BLUE_ACCENT, C_BLUE_ACCENT, 30 + (rows ? hang_px : 0), false, true);
        ++rows;
        p += n;
    }
    return rows;
}

static uint8_t push_math_rows(const char *p) {
    return push_math_rows_hanging(p, true);
}

/* Stack a quotient only when division is the outermost operation. Other
   expressions keep their operators and grouping as the evaluator wrote them. */
static void push_math_result(const char *text) {
    const char *expr = strncmp(text, "= ", 2) == 0 ? text + 2 : NULL;
    const char *slash = NULL;
    int depth = 0;
    bool absolute = false;
    if (expr) for (const char *p = expr; *p; ++p) {
        if (*p == '|') absolute = !absolute;
        if (*p == '(' || *p == '[') ++depth;
        if (*p == ')' || *p == ']') --depth;
        if (depth || absolute) continue;
        if (*p == '=' || *p == ';' || *p == ',' || *p == ' ' || *p == '<' || *p == '>') { slash = NULL; break; }
        if (*p == '/' && !slash) slash = p;
        else if ((*p == '+' || *p == '-') && p != expr) { slash = NULL; break; }
        else if (slash && (*p == '*' || *p == '/')) { slash = NULL; break; }
    }
    if (!slash || slash == expr || !slash[1] || (size_t)(slash - expr) >= 240) {
        push_math_rows(text);
        return;
    }
    char numerator[240];
    memcpy(numerator, expr, slash - expr);
    numerator[slash - expr] = 0;
    int nw = math_width(numerator), dw = math_width(slash + 1);
    /* Reserve A and B only for oversized operands without existing identifiers
       of those names. Keep the definitions available as scrollable rows. */
    bool labels_available = !strchr(expr, 'A') && !strchr(expr, 'B');
    bool label_num = labels_available && nw > MATH_ROW_WIDTH;
    bool label_den = labels_available && dw > MATH_ROW_WIDTH;
    if (label_num) nw = math_width("A");
    if (label_den) dw = math_width("B");
    int width = nw > dw ? nw : dw;
    if (width > MATH_ROW_WIDTH) width = MATH_ROW_WIDTH;
    push_math_rows_hanging(label_num ? "A" : numerator, false);
    ChatLine *last = &chat_history[chat_line_count - 1];
    if (nw <= width) last->indent += (width - nw) / 2;
    last->fraction_width = width;
    push_math_rows_hanging(label_den ? "B" : slash + 1, false);
    if (dw <= width) chat_history[chat_line_count - 1].indent += (width - dw) / 2;
    if (label_num || label_den) {
        static char definition[248];
        if (label_num) {
            snprintf(definition, sizeof(definition), "A = %s", numerator);
            push_math_rows(definition);
        }
        if (label_den) {
            snprintf(definition, sizeof(definition), "B = %s", slash + 1);
            push_math_rows(definition);
        }
    }
}
