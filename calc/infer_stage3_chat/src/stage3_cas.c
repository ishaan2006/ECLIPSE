/* calc/infer_stage3_chat/src/stage3_cas.c
   ECLIPSE computed CAS: command layer. The engine lives in the cas_*.inc files, included here so the whole CAS is
   one translation unit (static functions, no extra symbols). Every answer is derived by rules; nothing is looked up. */

/* On the calculator this file is built only into the VRAM overlay (tools/build_stage3_cas_overlay.py);
   the program itself reaches it through stage3_cas_overlay.c. */
#if !defined(__TICE__) || defined(ECLIPSE_CAS_OVERLAY)
#include "stage3_cas.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cas_core.inc"
#include "cas_text.inc"
#include "cas_poly.inc"

static char cas_exact[96];
static char cas_method[40];
static nid XV; /* the variable x */

const char *stage3_cas_last_exact(void) { return cas_exact; }
const char *stage3_cas_last_method(void) { return cas_method; }

static void set_method(const char *m) {
    if (!cas_method[0]) snprintf(cas_method, sizeof(cas_method), "%s", m);
}

/* ---- arena compaction: keeps only the nodes reachable from roots, renumbering them in place ---- */

static uint8_t node_bucket(uint8_t op, int32_t x, int32_t y) {
    uint32_t h = (uint32_t)op * 2654435761u ^ (uint32_t)x * 40503u ^ (uint32_t)y * 9973u;
    return (uint8_t)((h ^ (h >> 9) ^ (h >> 17)) & (CAS_HASH - 1));
}

#define GC_MARK 0x80

static void gc_mark(nid n) {
    while (n && !(OP(n) & GC_MARK)) {
        uint8_t op = OP(n);
        W.nodes[n].op |= GC_MARK;
        if (op == OP_ADD || op == OP_MUL || op == OP_POW) {
            gc_mark(A(n));
            n = B(n);
        } else if (op == OP_FN) {
            n = A(n);
        } else {
            return;
        }
    }
}

static void cas_compact(nid *roots, uint8_t count) {
    for (nid i = 1; i <= NUNDEF; ++i) W.nodes[i].op |= GC_MARK; /* fixed ids stay */
    for (uint8_t r = 0; r < count; ++r) gc_mark(roots[r]);
    nid k = 1;
    for (nid i = 1; i < cas_node_count; ++i)
        if (OP(i) & GC_MARK) W.nodes[i].next = k++;
    for (nid i = 1; i < cas_node_count; ++i) {
        if (!(OP(i) & GC_MARK)) continue;
        uint8_t op = OP(i) & ~GC_MARK;
        if (op == OP_ADD || op == OP_MUL || op == OP_POW) {
            W.nodes[i].x = W.nodes[A(i)].next;
            W.nodes[i].y = W.nodes[B(i)].next;
        } else if (op == OP_FN) {
            W.nodes[i].x = W.nodes[A(i)].next;
        }
    }
    for (uint8_t r = 0; r < count; ++r)
        if (roots[r]) roots[r] = W.nodes[roots[r]].next;
    memset(W.hash_heads, 0, sizeof(W.hash_heads));
    nid j = 1;
    for (nid i = 1; i < cas_node_count; ++i) {
        if (!(OP(i) & GC_MARK)) continue;
        W.nodes[j] = W.nodes[i];
        W.nodes[j].op &= ~GC_MARK;
        uint8_t b = node_bucket(W.nodes[j].op, W.nodes[j].x, W.nodes[j].y);
        W.nodes[j].next = W.hash_heads[b];
        W.hash_heads[b] = j;
        ++j;
    }
    cas_node_count = j;
}

/* ---- argument handling ---- */

#define CAS_MAX_ARGS 4
static const char *arg_text[CAS_MAX_ARGS];
static uint8_t arg_len[CAS_MAX_ARGS];
static uint8_t arg_count;

/* Splits at top-level commas (not inside brackets). */
static void split_args(const char *s) {
    arg_count = 0;
    int8_t depth = 0;
    const char *start = s;
    for (;; ++s) {
        char c = *s;
        if (c == '(' || c == '[') ++depth;
        else if (c == ')' || c == ']') --depth;
        if ((c == ',' && depth == 0) || !c) {
            if (arg_count < CAS_MAX_ARGS) {
                arg_text[arg_count] = start;
                arg_len[arg_count++] = (uint8_t)(s - start);
            }
            start = s + 1;
            if (!c) return;
        }
    }
}

static nid parse_arg(uint8_t i) { return i < arg_count ? parse_text(arg_text[i], arg_len[i]) : cas_fail("missing argument"); }

/* "lhs=rhs" -> lhs-rhs; anything without '=' is itself. */
static nid parse_equation(const char *s, size_t len) {
    const char *eq = memchr(s, '=', len);
    if (!eq) return parse_text(s, len);
    nid l = parse_text(s, (size_t)(eq - s));
    return sub(l, parse_text(eq + 1, len - (size_t)(eq - s) - 1));
}

/* The variable an expression is about: x if present, else its only variable, else x. */
static int32_t main_var_code;
static void find_vars(nid n) {
    switch (OP(n)) {
        case OP_VAR:
            if (X(n) < VAR_DERIVATIVE_STEP && (!main_var_code || X(n) == 'x')) main_var_code = X(n);
            return;
        case OP_ADD: case OP_MUL: case OP_POW:
            find_vars(A(n));
            find_vars(B(n));
            return;
        case OP_FN:
            find_vars(A(n));
            return;
        default:
            return;
    }
}
static nid main_var(nid n) {
    main_var_code = 0;
    find_vars(n);
    return var_node(main_var_code ? main_var_code : 'x');
}

/* ---- output ---- */

static char *co_out;
static uint8_t co_len, co_cap;

static bool out_str(const char *s) {
    while (*s) {
        if (co_len + 1 >= co_cap) return false;
        co_out[co_len++] = *s++;
    }
    co_out[co_len] = '\0';
    return true;
}

static bool is_free_of_vars(nid n) {
    switch (OP(n)) {
        case OP_VAR: return false;
        case OP_ADD: case OP_MUL: case OP_POW: return is_free_of_vars(A(n)) && is_free_of_vars(B(n));
        case OP_FN: return is_free_of_vars(A(n));
        default: return true;
    }
}

static bool out_node(nid n) {
    if (!n) return false;
    if (!print_node_into(n, co_out, &co_len, co_cap)) return false;
    return true;
}

/* Exact result, plus " (decimal)" when it is a constant that is not a plain rational. */
static bool out_value(nid n) {
    uint8_t start = co_len;
    if (!out_node(n)) return false;
    if (co_len - start < sizeof(cas_exact)) {
        memcpy(cas_exact, co_out + start, co_len - start);
        cas_exact[co_len - start] = '\0';
    }
    if (OP(n) != OP_NUM && OP(n) != OP_INF && n != NUNDEF && is_free_of_vars(n)) {
        fe_bad = false;
        float v = feval(n, 0, 0);
        if (!fe_bad) {
            char b[24];
            format_float(b, sizeof(b), v);
            if (!out_str(" (") || !out_str(b) || !out_str(")")) co_out[co_len = start + (uint8_t)strlen(cas_exact)] = '\0';
        }
    }
    return true;
}

#include "cas_calc.inc"
#include "cas_solve.inc"

/* ---- commands ---- */

static nid cmd_simplify(void) { return simplify(parse_arg(0)); }
static nid cmd_expand(void) { return expand(parse_arg(0)); }

static nid cmd_at(void) {
    nid f = parse_arg(0);
    for (uint8_t i = 1; i < arg_count && f; ++i) {
        const char *eq = memchr(arg_text[i], '=', arg_len[i]);
        nid v, val;
        if (eq) {
            v = parse_text(arg_text[i], (size_t)(eq - arg_text[i]));
            val = parse_text(eq + 1, arg_len[i] - (size_t)(eq - arg_text[i]) - 1);
        } else {
            v = main_var(f);
            val = parse_arg(i);
        }
        if (v && OP(v) != OP_VAR) return cas_fail("use at f,x=value");
        f = simplify(replace(f, v, val));
    }
    return f;
}

static nid cmd_trig(void) {
    nid f = parse_arg(0);
    if (f && !depends_on(f, NPI)) f = degrees_to_radians(f);
    return simplify(f);
}

/* A bare expression must not contain words other than function names (so "step int x" is not s*t*e*p). */
static bool looks_like_math(const char *s) {
    while (*s) {
        if (!is_letter(*s)) {
            ++s;
            continue;
        }
        const char *start = s;
        while (is_letter(*s)) ++s;
        if (s - start == 1) continue;
        cas_in = start;
        if (match_function_name() || !strncmp(start, "pi", 2) || !strncmp(start, "inf", 3)) {
            s = cas_in > start + 1 ? cas_in : start + 2;
            continue;
        }
        return false;
    }
    return true;
}

typedef nid (*cas_command_fn)(void);
static const struct { const char *name; uint8_t kind; cas_command_fn run; } cas_commands[] = {
    {"integrate ", 0, cmd_integrate}, {"int ", 0, cmd_integrate}, {"diff ", 0, cmd_diff},
    {"derivative ", 0, cmd_diff}, {"lim ", 0, cmd_limit}, {"limit ", 0, cmd_limit},
    {"series ", 1, cmd_series}, {"taylor ", 1, cmd_series}, {"solve ", 2, 0}, {"factor ", 0, cmd_factor},
    {"fac ", 0, cmd_factor}, {"expand ", 0, cmd_expand}, {"simp ", 0, cmd_simplify},
    {"simplify ", 0, cmd_simplify}, {"pf ", 0, cmd_partial_fractions}, {"apart ", 0, cmd_partial_fractions},
    {"at ", 0, cmd_at}, {"eval ", 0, cmd_at}, {"ode ", 3, 0}, {"trig ", 0, cmd_trig}, {"approx ", 4, 0},
};

bool stage3_cas_command(const char *text, char *out, uint8_t max_out) {
    if (!text || !out || max_out < 2) return false;
    while (*text == ' ') ++text;
    cas_reset();
    XV = var_node('x');
    cas_exact[0] = '\0';
    cas_method[0] = '\0';
    co_out = out;
    co_len = 0;
    co_cap = max_out;
    out[0] = '\0';
    uint8_t kind = 5;
    cas_command_fn run = cmd_simplify;
    for (uint8_t i = 0; i < sizeof(cas_commands) / sizeof(cas_commands[0]); ++i) {
        size_t len = strlen(cas_commands[i].name);
        if (strncmp(text, cas_commands[i].name, len) == 0) {
            text += len;
            kind = cas_commands[i].kind;
            run = cas_commands[i].run;
            break;
        }
    }
    while (*text == ' ') ++text;
    if (kind == 5 && !looks_like_math(text)) return false;
    split_args(text);
    bool ok;
    if (kind == 2) ok = run_solve(text);
    else if (kind == 3) ok = run_ode();
    else {
        nid r = kind == 4 ? parse_arg(0) : run();
        if (!r || cas_error) ok = false;
        else if (co_len) { /* the command printed its own answer */
            ok = true;
            if (!cas_exact[0]) snprintf(cas_exact, sizeof(cas_exact), "%s", out);
        } else if (kind == 4) {
            fe_bad = false;
            float v = feval(r, 0, 0);
            if (fe_bad || !is_free_of_vars(r)) cas_fail("not a number");
            else {
                format_float(out, max_out, v);
                snprintf(cas_exact, sizeof(cas_exact), "%s", out);
            }
            ok = !cas_error;
        } else ok = out_value(r);
    }
    if (cas_error && cas_error[0] == '!') return false;
    if (!ok) {
        cas_exact[0] = '\0';
        snprintf(out, max_out, "%s", cas_error ? cas_error : "result too long");
    }
    return true;
}

#endif
