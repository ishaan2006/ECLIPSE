/* cas_text.inc: parser (text -> canonical node) and printer (node -> text the parser reads back).
   Included by stage3_cas.c only. */

static const char *cas_in;
static uint8_t cas_depth;
static bool cas_abs_open;

static bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static bool is_digit(char c) { return c >= '0' && c <= '9'; }
static void skip_ws(void) {
    while (*cas_in == ' ') ++cas_in;
}

enum { NAMED_SQRT = 20, NAMED_SEC, NAMED_CSC, NAMED_COT, NAMED_EXP, NAMED_LOG10 };

/* Function names the parser accepts, longest first so "sinh" wins over "sin". */
static const struct { const char *name; uint8_t code; } cas_function_names[] = {
    {"arcsin", FN_ASIN}, {"arccos", FN_ACOS}, {"arctan", FN_ATAN}, {"asin", FN_ASIN}, {"acos", FN_ACOS},
    {"atan", FN_ATAN}, {"sinh", FN_SINH}, {"cosh", FN_COSH}, {"tanh", FN_TANH}, {"sqrt", NAMED_SQRT},
    {"sin", FN_SIN}, {"cos", FN_COS}, {"tan", FN_TAN}, {"sec", NAMED_SEC}, {"csc", NAMED_CSC},
    {"cot", NAMED_COT}, {"exp", NAMED_EXP}, {"abs", FN_ABS}, {"log", NAMED_LOG10}, {"ln", FN_LN},
};

static uint8_t match_function_name(void) {
    for (uint8_t i = 0; i < sizeof(cas_function_names) / sizeof(cas_function_names[0]); ++i) {
        size_t len = strlen(cas_function_names[i].name);
        if (strncmp(cas_in, cas_function_names[i].name, len) == 0) {
            cas_in += len;
            return cas_function_names[i].code;
        }
    }
    return 0;
}

static bool at_function_name(void) {
    const char *saved = cas_in;
    bool found = match_function_name() != 0;
    cas_in = saved;
    return found;
}

static nid apply_named_function(uint8_t code, nid arg) {
    switch (code) {
        case NAMED_SQRT: return pw(arg, NHALF);
        case NAMED_SEC: return pw(fn(FN_COS, arg), NM1);
        case NAMED_CSC: return pw(fn(FN_SIN, arg), NM1);
        case NAMED_COT: return dvd(fn(FN_COS, arg), fn(FN_SIN, arg));
        case NAMED_EXP: return pw(NE, arg);
        case NAMED_LOG10: return dvd(fn(FN_LN, arg), fn(FN_LN, inum(10)));
        default: return fn(code, arg);
    }
}

static nid parse_sum(void);
static nid parse_unary(void);
static nid parse_power(void);
static nid parse_primary(void);

/* Can an implicit multiplication continue here (2x, x(x+1), 3sin(x), (x+1)(x-1))? */
static bool starts_factor(void) {
    char c = *cas_in;
    return is_letter(c) || c == '(' || (c == '|' && !cas_abs_open);
}

static nid parse_number(void) {
    int64_t p = 0, q = 1;
    uint8_t digits = 0;
    while (is_digit(*cas_in)) {
        if (++digits > 9) return cas_fail("!number too long");
        p = p * 10 + (*cas_in++ - '0');
    }
    if (*cas_in == '.') {
        ++cas_in;
        while (is_digit(*cas_in)) {
            if (++digits > 9) return cas_fail("!number too long");
            p = p * 10 + (*cas_in++ - '0');
            q *= 10;
        }
    }
    if (!digits) return cas_fail("!syntax error");
    return num(p, q);
}

static nid parse_function_call(uint8_t code) {
    int32_t power = 0;
    skip_ws();
    if (*cas_in == '^') { /* sin^2 x, sin^-1 x */
        ++cas_in;
        bool minus = *cas_in == '-';
        if (minus) ++cas_in;
        if (!is_digit(*cas_in)) return cas_fail("!syntax error");
        while (is_digit(*cas_in)) power = power * 10 + (*cas_in++ - '0');
        if (minus) power = -power;
    }
    skip_ws();
    nid arg;
    if (*cas_in == '(' || (*cas_in == '|' && !cas_abs_open)) {
        arg = parse_primary(); /* only the bracket: sin(x)^2 is (sin x)^2 */
    } else {
        arg = parse_power();
        while (arg && (skip_ws(), starts_factor()) && !at_function_name()) arg = mul(arg, parse_power());
    }
    if (power == -1 && code >= FN_SIN && code <= FN_TAN) return fn((uint8_t)(code - FN_SIN + FN_ASIN), arg);
    nid r = apply_named_function(code, arg);
    return power ? pw(r, inum(power)) : r;
}

static nid parse_primary(void) {
    skip_ws();
    if (++cas_depth > 40) return cas_fail("!too deeply nested");
    nid r = 0;
    char c = *cas_in;
    if (is_digit(c) || c == '.') {
        r = parse_number();
    } else if (c == '(') {
        ++cas_in;
        bool saved = cas_abs_open;
        cas_abs_open = false;
        r = parse_sum();
        cas_abs_open = saved;
        skip_ws();
        if (*cas_in != ')') r = cas_fail("!missing )");
        else ++cas_in;
    } else if (c == '|' && !cas_abs_open) {
        ++cas_in;
        cas_abs_open = true;
        r = parse_sum();
        cas_abs_open = false;
        skip_ws();
        if (*cas_in != '|') r = cas_fail("!missing |");
        else {
            ++cas_in;
            r = fn(FN_ABS, r);
        }
    } else if (is_letter(c)) {
        uint8_t code = match_function_name();
        if (code) r = parse_function_call(code);
        else if (strncmp(cas_in, "pi", 2) == 0) {
            cas_in += 2;
            r = NPI;
        } else if (strncmp(cas_in, "inf", 3) == 0) {
            cas_in += 3;
            if (strncmp(cas_in, "inity", 5) == 0) cas_in += 5;
            r = inf_node(1);
        } else if (strncmp(cas_in, "oo", 2) == 0) {
            cas_in += 2;
            r = inf_node(1);
        } else if (c == 'e') {
            ++cas_in;
            r = NE;
        } else {
            int32_t code_point = (uint8_t)*cas_in++;
            while (*cas_in == '\'') {
                code_point += VAR_DERIVATIVE_STEP;
                ++cas_in;
            }
            r = var_node(code_point);
        }
    } else {
        r = cas_fail("!syntax error");
    }
    --cas_depth;
    return r;
}

static nid parse_power(void) {
    nid base = parse_primary();
    skip_ws();
    if (base && *cas_in == '^') {
        ++cas_in;
        return pw(base, parse_unary());
    }
    return base;
}

static nid parse_unary(void) {
    skip_ws();
    if (*cas_in == '-') {
        ++cas_in;
        nid v = parse_unary();
        if (v && OP(v) == OP_INF) return inf_node(-X(v));
        return neg(v);
    }
    if (*cas_in == '+') {
        ++cas_in;
        return parse_unary();
    }
    return parse_power();
}

static nid parse_product(void) {
    nid r = parse_unary();
    while (r) {
        skip_ws();
        char c = *cas_in;
        if (c == '*') {
            ++cas_in;
            r = mul(r, parse_unary());
        } else if (c == '/') {
            ++cas_in;
            r = dvd(r, parse_unary());
        } else if (starts_factor()) {
            r = mul(r, parse_power());
        } else {
            break;
        }
    }
    return r;
}

static nid parse_sum(void) {
    nid r = parse_product();
    while (r) {
        skip_ws();
        if (*cas_in == '+') {
            ++cas_in;
            r = add(r, parse_product());
        } else if (*cas_in == '-') {
            ++cas_in;
            r = sub(r, parse_product());
        } else {
            break;
        }
    }
    return r;
}

/* Parses all of [text, text+len). */
static nid parse_text(const char *text, size_t len) {
    static char piece[128];
    if (len >= sizeof(piece)) return cas_fail("!input too long");
    memcpy(piece, text, len);
    piece[len] = '\0';
    cas_in = piece;
    cas_depth = 0;
    cas_abs_open = false;
    nid r = parse_sum();
    skip_ws();
    if (r && *cas_in) return cas_fail(*cas_in == ')' ? "!unmatched )" : "!syntax error");
    return r;
}

/* ---- printer ---- */

static char *pr_out;
static uint8_t pr_len, pr_cap;
static bool pr_overflow;

static void pr_c(char c) {
    if (pr_len + 1 < pr_cap) pr_out[pr_len++] = c;
    else pr_overflow = true;
}
static void pr_s(const char *s) {
    while (*s) pr_c(*s++);
}
static void pr_i(int32_t v) {
    char b[14];
    snprintf(b, sizeof(b), "%ld", (long)v);
    pr_s(b);
}

static const char *const cas_fn_print_names[] = {"", "sin", "cos", "tan", "asin", "acos", "atan", "ln", "abs", "sinh", "cosh", "tanh"};

static bool is_reciprocal_power(nid n) { return OP(n) == OP_POW && OP(B(n)) == OP_NUM && X(B(n)) < 0; }

/* 1 sum, 2 product or quotient or sign, 3 power, 4 atom. */
static uint8_t node_prec(nid n) {
    switch (OP(n)) {
        case OP_ADD: return 1;
        case OP_MUL: return 2;
        case OP_NUM: return (X(n) < 0 || Y(n) != 1) ? 2 : 4;
        case OP_POW:
            if (is_reciprocal_power(n)) return 2;
            return B(n) == NHALF ? 4 : 3;
        case OP_INF: return X(n) < 0 ? 2 : 4;
        default: return 4;
    }
}

static void pr_node(nid n, uint8_t need);
static void pr_mul(nid n, bool flip);

/* Does this factor print starting with a digit (so it needs an explicit * after a number)? */
static bool prints_leading_digit(nid f) {
    return OP(f) == OP_NUM || (OP(f) == OP_POW && OP(A(f)) == OP_NUM && B(f) != NHALF);
}
static bool prints_in_parens(nid f) { return OP(f) == OP_ADD || (OP(f) == OP_POW && OP(A(f)) == OP_ADD && B(f) != NHALF); }

static void pr_factor_list(nid chain, bool denominator, bool after_number) {
    bool first = true;
    nid prev = 0;
    for (nid it = chain;;) {
        nid f = OP(it) == OP_MUL ? A(it) : it;
        bool is_den = is_reciprocal_power(f);
        if (is_den == denominator) {
            if (!first || after_number) {
                bool implicit = (first && after_number && !prints_leading_digit(f)) ||
                                (!first && prints_in_parens(prev) && prints_in_parens(f));
                if (!implicit) pr_c('*');
            }
            if (!denominator) {
                pr_node(f, 3);
            } else {
                rat e = rat_val(B(f));
                e.p = -e.p;
                if (rat_is(e, 1, 1)) pr_node(A(f), 3);
                else if (rat_is(e, 1, 2)) {
                    pr_s("sqrt(");
                    pr_node(A(f), 0);
                    pr_c(')');
                } else {
                    pr_node(A(f), 4);
                    pr_c('^');
                    if (e.q == 1) pr_i(e.p);
                    else {
                        pr_c('(');
                        pr_i(e.p);
                        pr_c('/');
                        pr_i(e.q);
                        pr_c(')');
                    }
                }
            }
            first = false;
            prev = f;
        }
        if (OP(it) != OP_MUL) break;
        it = B(it);
    }
}

/* Prints a product as  [-]coef*factors/(den*factors); flip negates it (used for "a-b" inside sums). */
static void pr_mul(nid n, bool flip) {
    rat c = {1, 1};
    nid chain = 0;
    if (OP(n) == OP_NUM) c = rat_val(n);
    else if (OP(n) == OP_MUL && OP(A(n)) == OP_NUM) {
        c = rat_val(A(n));
        chain = B(n);
    } else chain = n;
    if (flip) c.p = -c.p;
    if (c.p < 0) {
        pr_c('-');
        c.p = -c.p;
    }
    uint8_t numerators = 0, denominators = 0;
    for (nid it = chain; it;) {
        nid f = OP(it) == OP_MUL ? A(it) : it;
        if (is_reciprocal_power(f)) ++denominators;
        else ++numerators;
        it = OP(it) == OP_MUL ? B(it) : 0;
    }
    bool wrote_number = false;
    if (c.p != 1 || numerators == 0) {
        pr_i(c.p);
        wrote_number = true;
    }
    if (numerators) pr_factor_list(chain, false, wrote_number);
    if (c.q != 1 || denominators) {
        pr_c('/');
        bool paren = (c.q != 1) + denominators > 1;
        if (paren) pr_c('(');
        bool den_number = false;
        if (c.q != 1) {
            pr_i(c.q);
            den_number = true;
        }
        if (denominators) pr_factor_list(chain, true, den_number);
        if (paren) pr_c(')');
    }
}

static void pr_term(nid t, bool flip) {
    if (OP(t) == OP_MUL || OP(t) == OP_NUM || is_reciprocal_power(t)) {
        pr_mul(t, flip);
    } else {
        if (flip) pr_c('-');
        pr_node(t, 2);
    }
}

static void pr_node(nid n, uint8_t need) {
    if (pr_overflow) return;
    bool paren = node_prec(n) < need;
    if (paren) pr_c('(');
    switch (OP(n)) {
        case OP_ADD: {
            bool first = true;
            for (nid it = n;;) {
                nid t = OP(it) == OP_ADD ? A(it) : it;
                if (first) pr_term(t, false);
                else if (negative_leading(t)) {
                    pr_c('-');
                    pr_term(t, true);
                } else {
                    pr_c('+');
                    pr_term(t, false);
                }
                first = false;
                if (OP(it) != OP_ADD) break;
                it = B(it);
            }
            break;
        }
        case OP_MUL: case OP_NUM:
            pr_mul(n, false);
            break;
        case OP_POW:
            if (is_reciprocal_power(n)) {
                pr_mul(n, false);
            } else if (B(n) == NHALF) {
                pr_s("sqrt(");
                pr_node(A(n), 0);
                pr_c(')');
            } else {
                if (A(n) == NE) pr_c('e');
                else pr_node(A(n), 4);
                pr_c('^');
                nid e = B(n);
                bool bare = (is_int(e) && X(e) >= 0) || OP(e) == OP_VAR || OP(e) == OP_CONST;
                if (!bare) pr_c('(');
                pr_node(e, 0);
                if (!bare) pr_c(')');
            }
            break;
        case OP_VAR: {
            int32_t code = X(n);
            pr_c((char)(code % VAR_DERIVATIVE_STEP));
            for (int32_t k = code / VAR_DERIVATIVE_STEP; k > 0; --k) pr_c('\'');
            break;
        }
        case OP_CONST:
            pr_s(X(n) == CONST_PI ? "pi" : "e");
            break;
        case OP_FN:
            if (Y(n) == FN_ABS) {
                pr_c('|');
                pr_node(A(n), 0);
                pr_c('|');
            } else {
                pr_s(cas_fn_print_names[Y(n)]);
                bool bars = OP(A(n)) == OP_FN && Y(A(n)) == FN_ABS; /* ln|x| */
                if (!bars) pr_c('(');
                pr_node(A(n), 0);
                if (!bars) pr_c(')');
            }
            break;
        case OP_INF:
            pr_s(X(n) < 0 ? "-inf" : "inf");
            break;
        default:
            pr_s("undefined");
            break;
    }
    if (paren) pr_c(')');
}

/* Appends the printed node at out[*len]; false if it did not fit. */
static bool print_node_into(nid n, char *out, uint8_t *len, uint8_t cap) {
    pr_out = out;
    pr_len = *len;
    pr_cap = cap;
    pr_overflow = false;
    pr_node(n, 0);
    out[pr_len] = '\0';
    *len = pr_len;
    return !pr_overflow;
}

/* Six significant digits; plain notation from 1e-4 to 1e7. */
static void format_float(char *out, uint8_t cap, float v) {
    if (v != v || v > 3.0e38f || v < -3.0e38f) {
        snprintf(out, cap, "undefined");
        return;
    }
    char sign[2] = {0, 0};
    if (v < 0) {
        sign[0] = '-';
        v = -v;
    }
    if (v == 0.0f) {
        snprintf(out, cap, "0");
        return;
    }
    int32_t e10 = 0;
    float m = v;
    while (m >= 10.0f) { m /= 10.0f; ++e10; }
    while (m < 1.0f) { m *= 10.0f; --e10; }
    int32_t scaled = (int32_t)(m * 100000.0f + 0.5f); /* 6 significant digits */
    if (scaled >= 1000000) { scaled /= 10; ++e10; }
    char digits[8];
    snprintf(digits, sizeof(digits), "%ld", (long)scaled);
    int8_t last = 5;
    while (last > 0 && digits[last] == '0') --last;
    char body[24];
    uint8_t k = 0;
    if (e10 >= -4 && e10 < 7) {
        if (e10 < 0) {
            body[k++] = '0';
            body[k++] = '.';
            for (int32_t z = -1; z > e10; --z) body[k++] = '0';
            for (int8_t i = 0; i <= last; ++i) body[k++] = digits[i];
        } else {
            for (int8_t i = 0; i <= 6; ++i) {
                if (i > last && i > e10) break;
                if (i == e10 + 1) body[k++] = '.';
                body[k++] = i <= last ? digits[i] : '0';
            }
        }
        body[k] = '\0';
        snprintf(out, cap, "%s%s", sign, body);
    } else {
        body[k++] = digits[0];
        if (last > 0) {
            body[k++] = '.';
            for (int8_t i = 1; i <= last; ++i) body[k++] = digits[i];
        }
        body[k] = '\0';
        snprintf(out, cap, "%s%se%ld", sign, body, (long)e10);
    }
}
