/* cas_solve.inc: equations (isolation, polynomial roots, substitution, numeric fallback), inequalities, linear
   systems, limits (extended-real evaluation with L'Hopital), Taylor series, ODEs and definite integrals.
   Included by stage3_cas.c only. */

/* ---- isolation: undo the operations around the single occurrence of v ---- */

#define MAX_SOLUTIONS 8
static nid sol[MAX_SOLUTIONS];
static uint8_t sol_count;
static char sol_period; /* 0, '2' (+2k*pi) or '1' (+k*pi) */

static void add_solution(nid s) {
    if (!s || s == NUNDEF || sol_count >= MAX_SOLUTIONS) return;
    for (uint8_t i = 0; i < sol_count; ++i)
        if (sol[i] == s) return;
    sol[sol_count++] = s;
}

static void isolate_all(nid e, nid v, nid rhs) {
    while (e && rhs && !cas_error && e != v) {
        if (!depends_on(e, v)) return;
        uint8_t op = OP(e);
        if (op == OP_ADD || op == OP_MUL) {
            nid dep = 0, rest = op == OP_ADD ? N0 : N1;
            for (nid it = e;;) {
                nid t = OP(it) == op ? A(it) : it;
                if (depends_on(t, v)) {
                    if (dep) return; /* v occurs in two places */
                    dep = t;
                } else {
                    rest = op == OP_ADD ? add(rest, t) : mul(rest, t);
                }
                if (OP(it) != op) break;
                it = B(it);
            }
            rhs = op == OP_ADD ? sub(rhs, rest) : dvd(rhs, rest);
            e = dep;
        } else if (op == OP_POW) {
            nid b = A(e), k = B(e);
            if (!depends_on(k, v)) {
                nid root = pw(rhs, pw(k, NM1));
                if (is_int(k) && !(X(k) & 1)) isolate_all(b, v, neg(root));
                rhs = root;
                e = b;
            } else if (!depends_on(b, v)) {
                rhs = dvd(fn(FN_LN, rhs), fn(FN_LN, b));
                e = k;
            } else {
                return;
            }
        } else if (op == OP_FN) {
            nid a = A(e);
            switch (Y(e)) {
                case FN_SIN:
                    sol_period = '2';
                    isolate_all(a, v, sub(NPI, fn(FN_ASIN, rhs)));
                    rhs = fn(FN_ASIN, rhs);
                    break;
                case FN_COS:
                    sol_period = '2';
                    isolate_all(a, v, neg(fn(FN_ACOS, rhs)));
                    rhs = fn(FN_ACOS, rhs);
                    break;
                case FN_TAN:
                    sol_period = '1';
                    rhs = fn(FN_ATAN, rhs);
                    break;
                case FN_ASIN: rhs = fn(FN_SIN, rhs); break;
                case FN_ACOS: rhs = fn(FN_COS, rhs); break;
                case FN_ATAN: rhs = fn(FN_TAN, rhs); break;
                case FN_LN: rhs = pw(NE, rhs); break;
                case FN_ABS:
                    isolate_all(a, v, neg(rhs));
                    break;
                case FN_SINH: rhs = fn(FN_LN, add(rhs, sqrt_of(add(square(rhs), N1)))); break;
                case FN_COSH:
                    rhs = fn(FN_LN, add(rhs, sqrt_of(sub(square(rhs), N1))));
                    isolate_all(a, v, neg(rhs));
                    break;
                default: rhs = mul(NHALF, fn(FN_LN, dvd(add(N1, rhs), sub(N1, rhs)))); break;
            }
            e = a;
        } else {
            return;
        }
    }
    if (e == v) add_solution(rhs);
}

static nid isolate_one(nid e, nid v, nid rhs) {
    nid saved[MAX_SOLUTIONS];
    uint8_t saved_count = sol_count;
    memcpy(saved, sol, sizeof(saved));
    sol_count = 0;
    isolate_all(e, v, rhs);
    nid r = sol_count ? sol[0] : 0;
    sol_count = saved_count;
    memcpy(sol, saved, sizeof(saved));
    return r;
}

/* ---- roots of one equation ---- */

#define MAX_ROOTS 12
static struct { float x; nid exact; } roots[MAX_ROOTS];
static uint8_t root_count;
static nid complex_re, complex_im; /* one complex pair re +- im*i */

static void add_root(float x, nid exact) {
    for (uint8_t i = 0; i < root_count; ++i)
        if (fabsf(roots[i].x - x) < 1e-4f * (1.0f + fabsf(x))) return;
    if (root_count >= MAX_ROOTS) return;
    uint8_t j = root_count++;
    while (j > 0 && roots[j - 1].x > x) {
        roots[j] = roots[j - 1];
        --j;
    }
    roots[j].x = x;
    roots[j].exact = exact;
}

static void add_exact_root(nid r) {
    bool ok;
    float x = fval(r, 0, 0, &ok);
    if (ok) add_root(x, r);
}

static bool is_binomial(const poly *f) {
    for (int8_t i = 1; i < f->deg; ++i)
        if (f->c[i].p) return false;
    return f->c[0].p != 0;
}

/* Real roots of a polynomial (exact where the factor has degree <= 2 or is a x^n + c, numeric otherwise). */
static void polynomial_roots(const poly *p) {
    if (!poly_factor(p)) return;
    uint8_t count = factor_count;
    poly local[CAS_MAX_FACTORS];
    memcpy(local, W.factors, sizeof(poly) * count);
    for (uint8_t i = 0; i < count && !cas_error; ++i) {
        const poly *f = &local[i];
        if (f->deg == 1) {
            add_exact_root(num_rat(rat_div(rat_sub((rat){0, 1}, f->c[0]), f->c[1])));
        } else if (f->deg == 2) {
            rat a = f->c[2], b = f->c[1];
            rat disc = rat_sub(rat_mul(b, b), rat_mul((rat){4, 1}, rat_mul(a, f->c[0])));
            nid re = num_rat(rat_div(rat_sub((rat){0, 1}, b), rat_mul((rat){2, 1}, a)));
            nid half = dvd(sqrt_of(num_rat(disc.p < 0 ? rat_sub((rat){0, 1}, disc) : disc)), num_rat(rat_mul((rat){2, 1}, a)));
            if (disc.p >= 0) {
                add_exact_root(add(re, half));
                add_exact_root(sub(re, half));
            } else if (!complex_im) {
                complex_re = re;
                complex_im = half;
            }
        } else if (is_binomial(f)) { /* a x^n + c: x = (-c/a)^(1/n), and its negative for even n */
            nid r = pw(num_rat(rat_div(rat_sub((rat){0, 1}, f->c[0]), f->c[f->deg])), num(1, f->deg));
            add_exact_root(r);
            if (!(f->deg & 1)) add_exact_root(neg(r));
        } else {
            float xs[PDEG];
            uint8_t n = poly_real_roots_numeric(f, xs, PDEG);
            for (uint8_t k = 0; k < n; ++k) add_root(xs[k], 0);
        }
    }
}

/* Sign changes of f on [-60, 60], refined by bisection. */
static void numeric_roots(nid f, nid v) {
    bool ok_prev = false;
    float x_prev = -60.0f, y_prev = 0;
    for (int16_t i = 0; i <= 480 && root_count < MAX_ROOTS; ++i) {
        float x = -60.0f + 0.25f * i;
        bool ok;
        float y = fval(f, v, x, &ok);
        if (ok && y == 0.0f) add_root(x, 0);
        else if (ok && ok_prev && ((y < 0) != (y_prev < 0))) {
            float lo = x_prev, hi = x, ylo = y_prev;
            for (uint8_t k = 0; k < 40; ++k) {
                float mid = 0.5f * (lo + hi), ym = fval(f, v, mid, &ok);
                if (!ok) break;
                if ((ym < 0) == (ylo < 0)) {
                    lo = mid;
                    ylo = ym;
                } else {
                    hi = mid;
                }
            }
            float mid = 0.5f * (lo + hi), ym = fval(f, v, mid, &ok);
            if (ok && fabsf(ym) < 1e-3f * (1.0f + fabsf(y) + fabsf(y_prev))) add_root(mid, 0);
        }
        ok_prev = ok;
        x_prev = x;
        y_prev = y;
    }
    set_method("numeric");
}

/* All real roots of e = 0 in v. */
static void equation_roots(nid e, nid v) {
    root_count = 0;
    complex_re = complex_im = 0;
    sol_period = 0;
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new();
    const char *saved = attempt_begin();
    bool rational = ratfun(e, v, N, D);
    if (!attempt_end(saved)) rational = false;
    if (rational) {
        if (N->deg < 0) {
            poly_sp = mark;
            cas_fail("true for all x");
            return;
        }
        set_method("factor");
        polynomial_roots(N);
        /* drop roots of the denominator */
        for (uint8_t i = 0; i < root_count;) {
            if (fabsf(poly_eval_float(D, roots[i].x)) < 1e-6f) {
                memmove(&roots[i], &roots[i + 1], sizeof(roots[0]) * (root_count - i - 1));
                --root_count;
            } else {
                ++i;
            }
        }
        poly_sp = mark;
        return;
    }
    poly_sp = mark;
    sol_count = 0;
    isolate_all(e, v, N0);
    if (sol_count) set_method("isolate");
    /* a polynomial in some subexpression u (e^x, sin x, ln x, ...) */
    if (!sol_count) {
        unsigned int base = cas_list_sp;
        candidate_count = 0;
        collect_candidates(e, v);
        unsigned int end = cas_list_sp;
        nid t = make_t();
        for (unsigned int i = base; i < end && !sol_count && !cas_error; ++i) {
            nid u = W.list[i];
            nid q = replace_powers(e, u, t);
            if (!q || depends_on(q, v) || !depends_on(q, t)) continue;
            uint8_t m2 = poly_sp;
            poly *P = poly_new(), *Dq = poly_new();
            saved = attempt_begin();
            if (ratfun(q, t, P, Dq) && P->deg >= 1) {
                polynomial_roots(P);
                uint8_t n = root_count;
                root_count = 0;
                for (uint8_t k = 0; k < n; ++k)
                    if (roots[k].exact) isolate_all(u, v, roots[k].exact);
                if (sol_count) set_method("substitution");
            }
            attempt_end(saved);
            poly_sp = m2;
        }
        cas_list_sp = base;
        complex_re = complex_im = 0;
    }
    for (uint8_t i = 0; i < sol_count; ++i) {
        bool ok1, ok2;
        nid s = sol[i];
        float x = fval(s, 0, 0, &ok1), y = fval(e, v, x, &ok2);
        if (ok1 && ok2 && fabsf(y) < 1e-3f * (1.0f + fabsf(x))) add_root(x, s);
    }
    if (!sol_count && !root_count) numeric_roots(e, v);
}

static bool out_root(uint8_t i) {
    if (roots[i].exact) return out_node(roots[i].exact);
    char b[20];
    format_float(b, sizeof(b), roots[i].x);
    return out_str(b);
}

/* ---- inequalities ---- */

static bool inequality_holds(nid e, nid v, float x, uint8_t rel, bool *defined) {
    float y = fval(e, v, x, defined);
    if (!*defined) return false;
    if (fabsf(y) < 1e-6f) y = 0;
    switch (rel) {
        case '<': return y < 0;
        case '>': return y > 0;
        case 'l': return y <= 0;
        default: return y >= 0;
    }
}

static bool solve_inequality(nid e, nid v, uint8_t rel) {
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new();
    if (ratfun(e, v, N, D)) {
        root_count = 0;
        complex_re = complex_im = 0;
        polynomial_roots(N);
        polynomial_roots(D);
    } else {
        equation_roots(e, v);
    }
    poly_sp = mark;
    if (cas_error) return false;
    /* segments: interval 0, point 0, interval 1, point 1, ... interval m */
    uint8_t m = root_count, segs = (uint8_t)(2 * m + 1);
    bool truth[2 * MAX_ROOTS + 1];
    for (uint8_t s = 0; s < segs; ++s) {
        float x;
        uint8_t i = s / 2;
        if (s & 1) x = roots[i].x;
        else if (m == 0) x = 0;
        else if (i == 0) x = roots[0].x - 1.0f;
        else if (i == m) x = roots[m - 1].x + 1.0f;
        else x = 0.5f * (roots[i - 1].x + roots[i].x);
        bool defined;
        truth[s] = inequality_holds(e, v, x, rel, &defined);
    }
    bool any = false;
    for (uint8_t s = 0; s < segs;) {
        if (!truth[s]) {
            ++s;
            continue;
        }
        uint8_t t = s;
        while (t + 1 < segs && truth[t + 1]) ++t;
        if (any && !out_str(" or ")) return false;
        any = true;
        bool left_inf = s == 0, right_inf = t == segs - 1;
        if (left_inf && right_inf) return out_str("all x");
        if (s == t && (s & 1)) {
            if (!out_str("x=") || !out_root(s / 2)) return false;
        } else if (left_inf) {
            if (!out_str((t & 1) ? "x<=" : "x<") || !out_root(t / 2)) return false;
        } else if (right_inf) {
            if (!out_str((s & 1) ? "x>=" : "x>") || !out_root((s & 1) ? s / 2 : s / 2 - 1)) return false;
        } else {
            if (!out_root((s & 1) ? s / 2 : s / 2 - 1) || !out_str((s & 1) ? "<=x" : "<x") ||
                !out_str((t & 1) ? "<=" : "<") || !out_root(t / 2))
                return false;
        }
        s = (uint8_t)(t + 1);
    }
    return any ? true : out_str("no solution");
}

/* ---- linear systems: "eq1; eq2; ..." ---- */

static int32_t sys_vars[CAS_SYS_N];
static uint8_t sys_var_count;

static void collect_vars(nid n) {
    switch (OP(n)) {
        case OP_VAR: {
            for (uint8_t i = 0; i < sys_var_count; ++i)
                if (sys_vars[i] == X(n)) return;
            if (sys_var_count >= CAS_SYS_N - 1) {
                cas_fail("too many unknowns");
                return;
            }
            uint8_t j = sys_var_count++;
            while (j > 0 && sys_vars[j - 1] > X(n)) {
                sys_vars[j] = sys_vars[j - 1];
                --j;
            }
            sys_vars[j] = X(n);
            return;
        }
        case OP_ADD: case OP_MUL: case OP_POW:
            collect_vars(A(n));
            collect_vars(B(n));
            return;
        case OP_FN:
            collect_vars(A(n));
            return;
        default:
            return;
    }
}

static bool solve_linear_system(const char *text) {
    nid eqs[CAS_SYS_N];
    uint8_t count = 0;
    sys_var_count = 0;
    while (*text && count < CAS_SYS_N) {
        const char *end = strchr(text, ';');
        size_t len = end ? (size_t)(end - text) : strlen(text);
        eqs[count] = expand(parse_equation(text, len));
        if (!eqs[count]) return false;
        collect_vars(eqs[count++]);
        text += len + (end ? 1 : 0);
        while (*text == ' ') ++text;
    }
    if (cas_error) return false;
    uint8_t n = sys_var_count;
    for (uint8_t r = 0; r < count; ++r) {
        nid rest = eqs[r];
        for (uint8_t c = 0; c < n; ++c) {
            nid coef = diff(eqs[r], var_node(sys_vars[c]));
            if (!coef || !is_num(coef)) {
                cas_fail("system is not linear");
                return false;
            }
            W.system[r][c] = rat_val(coef);
            rest = replace(rest, var_node(sys_vars[c]), N0);
        }
        if (!rest || !is_num(rest)) return false;
        W.system[r][n] = rat_val(neg(rest));
    }
    int8_t rank = solve_system(count, n);
    if (rank < 0) return out_str("no solution");
    if (rank < n) return out_str("infinitely many");
    set_method("elimination");
    for (uint8_t c = 0; c < n; ++c) {
        char head[6];
        snprintf(head, sizeof(head), "%s%c=", c ? ", " : "", (char)sys_vars[c]);
        if (!out_str(head) || !out_node(num_rat(W.system[c][n]))) return false;
    }
    return true;
}

/* ---- solve command ---- */

static bool run_solve(const char *text) {
    if (strchr(text, ';')) return solve_linear_system(text);
    uint8_t rel = 0;
    const char *at = strpbrk(text, "<>");
    size_t len = strlen(text);
    nid e;
    if (at) {
        rel = (uint8_t)*at;
        size_t skip = at[1] == '=' ? 2 : 1;
        if (skip == 2) rel = rel == '<' ? 'l' : 'g';
        nid l = parse_text(text, (size_t)(at - text));
        e = sub(l, parse_text(at + skip, len - (size_t)(at - text) - skip));
    } else {
        e = parse_equation(text, len);
    }
    if (!e) return false;
    nid v = main_var(e);
    if (rel) return solve_inequality(e, v, rel);
    equation_roots(e, v);
    if (cas_error) return false;
    char head[4] = {(char)X(v), '=', 0, 0};
    if (!root_count && !complex_im) return out_str("no solution");
    if (!out_str(head)) return false;
    if (root_count == 2 && roots[0].exact && roots[1].exact && neg(roots[0].exact) == roots[1].exact) {
        if (!out_str("+-") || !out_node(roots[1].exact)) return false;
    } else {
        for (uint8_t i = 0; i < root_count; ++i)
            if ((i && !out_str(", ")) || !out_root(i)) return false;
    }
    if (complex_im) {
        if (root_count && !out_str(", ")) return false;
        if (complex_re != N0 && !out_node(complex_re)) return false;
        if (!out_str("+-")) return false;
        if (complex_im != N1 && (!out_node(complex_im) || !out_str("*"))) return false;
        if (!out_str("i")) return false;
    }
    if (root_count == 1 && roots[0].exact) snprintf(cas_exact, sizeof(cas_exact), "%s", co_out + 2);
    if (sol_period) return out_str(sol_period == '2' ? " (+2k*pi)" : " (+k*pi)");
    return true;
}

static nid recognise_constant(float x);

/* ---- limits ---- */

enum { LIM_FINITE, LIM_POS_INF, LIM_NEG_INF, LIM_INF, LIM_BOUNDED, LIM_UNKNOWN };
typedef struct { uint8_t kind; nid value; } limval;

static nid lim_var, lim_point;
static uint8_t lim_depth;

static limval lim_make(uint8_t kind, nid value) {
    limval r = {kind, value};
    return r;
}
static bool lim_infinite(uint8_t k) { return k >= LIM_POS_INF && k <= LIM_INF; }
static float sign_of(nid n) {
    bool ok;
    float x = fval(n, 0, 0, &ok);
    return ok ? x : 0;
}


static limval lim_eval(nid n);

static bool contains_log(nid n) {
    if (OP(n) == OP_FN) return Y(n) == FN_LN || (Y(n) >= FN_ASIN && Y(n) <= FN_ATAN) || contains_log(A(n));
    if (OP(n) == OP_ADD || OP(n) == OP_MUL || OP(n) == OP_POW) return contains_log(A(n)) || contains_log(B(n));
    return false;
}

/* a/b + c/d + ... over a common denominator (largest power of each denominator base): returns num * den^-1. */
static nid combine_fractions(nid n, nid *num_out, nid *den_out) {
    nid bases[6], den = N1, sum = N0;
    int32_t powers[6];
    uint8_t count = 0;
    for (nid it = n;;) {
        nid t = OP(it) == OP_ADD ? A(it) : it;
        for (nid jt = t;;) {
            nid f = OP(jt) == OP_MUL ? A(jt) : jt;
            if (is_reciprocal_power(f) && is_int(B(f))) {
                uint8_t k = 0;
                while (k < count && bases[k] != A(f)) ++k;
                if (k == count) {
                    if (count == 6) return 0;
                    bases[count] = A(f);
                    powers[count++] = 0;
                }
                if (-X(B(f)) > powers[k]) powers[k] = -X(B(f));
            }
            if (OP(jt) != OP_MUL) break;
            jt = B(jt);
        }
        if (OP(it) != OP_ADD) break;
        it = B(it);
    }
    if (!count) return 0;
    for (uint8_t k = 0; k < count; ++k) den = mul(den, pw(bases[k], inum(powers[k])));
    for (nid it = n;;) {
        sum = add(sum, expand(mul(OP(it) == OP_ADD ? A(it) : it, den)));
        if (OP(it) != OP_ADD) break;
        it = B(it);
    }
    *num_out = sum;
    *den_out = den;
    return sum;
}

/* Exact limit of a rational function; false if n is not one or the point is not rational/infinite. */
static bool lim_rational(nid n, limval *out) {
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new();
    const char *saved = attempt_begin();
    bool ok = ratfun(n, lim_var, N, D) && N->deg >= 0;
    if (!attempt_end(saved)) ok = false;
    if (ok && OP(lim_point) == OP_INF) {
        rat lead = rat_div(N->c[N->deg], D->c[D->deg]);
        bool odd = ((N->deg - D->deg) & 1) && X(lim_point) < 0;
        if (N->deg < D->deg) *out = lim_make(LIM_FINITE, N0);
        else if (N->deg == D->deg) *out = lim_make(LIM_FINITE, num_rat(lead));
        else *out = lim_make(((lead.p > 0) != odd) ? LIM_POS_INF : LIM_NEG_INF, 0);
    } else if (ok && is_num(lim_point)) {
        rat a = rat_val(lim_point), d = poly_eval(D, a), nv = poly_eval(N, a);
        *out = d.p ? lim_make(LIM_FINITE, num_rat(rat_div(nv, d))) : lim_make(LIM_INF, 0);
    } else {
        ok = false;
    }
    poly_sp = mark;
    if (ok) set_method("rational function");
    return ok && !cas_error;
}

/* Limit of N/D when both go to 0 or both to infinity: rational cancellation first, then L'Hopital. */
static limval lim_quotient(nid N, nid D) {
    if (++lim_depth > 7 || cas_error) {
        --lim_depth;
        return lim_make(LIM_UNKNOWN, 0);
    }
    nid mark = node_mark();
    set_method("L'Hopital");
    limval r = lim_eval(simplify(dvd(diff(N, lim_var), diff(D, lim_var))));
    if (r.kind == LIM_UNKNOWN) node_rollback(mark);
    --lim_depth;
    return r;
}

static limval lim_eval(nid n) {
    if (!n || cas_error) return lim_make(LIM_UNKNOWN, 0);
    if (!depends_on(n, lim_var)) return lim_make(LIM_FINITE, n);
    bool at_inf = OP(lim_point) == OP_INF;
    if (n == lim_var) return at_inf ? lim_make(X(lim_point) > 0 ? LIM_POS_INF : LIM_NEG_INF, 0) : lim_make(LIM_FINITE, lim_point);
    if (!at_inf) {
        const char *saved = attempt_begin();
        nid s = replace(n, lim_var, lim_point);
        bool ok = attempt_end(saved) && s && !contains_bad(s);
        if (ok) {
            fval(s, 0, 0, &ok);
            if (ok) return lim_make(LIM_FINITE, s);
        }
    }
    limval rational;
    if (lim_rational(n, &rational)) return rational;
    switch (OP(n)) {
        case OP_ADD: {
            nid sum = N0;
            uint8_t pos = 0, negs = 0, unsigned_inf = 0, bounded = 0;
            for (nid it = n;;) {
                limval l = lim_eval(OP(it) == OP_ADD ? A(it) : it);
                switch (l.kind) {
                    case LIM_FINITE: sum = add(sum, l.value); break;
                    case LIM_POS_INF: ++pos; break;
                    case LIM_NEG_INF: ++negs; break;
                    case LIM_INF: ++unsigned_inf; break;
                    case LIM_BOUNDED: ++bounded; break;
                    default: return l;
                }
                if (OP(it) != OP_ADD) break;
                it = B(it);
            }
            if ((pos && negs) || unsigned_inf > 1 || (unsigned_inf && (pos || negs))) {
                nid num_part, den_part;
                if (combine_fractions(n, &num_part, &den_part)) return lim_quotient(num_part, den_part);
                return lim_make(LIM_UNKNOWN, 0);
            }
            if (unsigned_inf) return lim_make(LIM_INF, 0);
            if (pos) return lim_make(LIM_POS_INF, 0);
            if (negs) return lim_make(LIM_NEG_INF, 0);
            return lim_make(bounded ? LIM_BOUNDED : LIM_FINITE, sum);
        }
        case OP_MUL: {
            nid prod = N1, num_part = N1, den_part = N1, zero_part = N1, inf_part = N1;
            uint8_t zeros = 0, infs = 0, bounded = 0;
            bool unsigned_inf = false;
            float sign = 1;
            for (nid it = n;;) {
                nid f = OP(it) == OP_MUL ? A(it) : it;
                if (is_reciprocal_power(f)) den_part = mul(den_part, pw(f, NM1));
                else num_part = mul(num_part, f);
                limval l = lim_eval(f);
                switch (l.kind) {
                    case LIM_FINITE:
                        if (l.value == N0) {
                            ++zeros;
                            zero_part = mul(zero_part, f);
                        } else {
                            prod = mul(prod, l.value);
                            sign *= sign_of(l.value);
                        }
                        break;
                    case LIM_POS_INF: case LIM_NEG_INF: case LIM_INF:
                        ++infs;
                        inf_part = mul(inf_part, f);
                        if (l.kind == LIM_NEG_INF) sign = -sign;
                        if (l.kind == LIM_INF) unsigned_inf = true;
                        break;
                    case LIM_BOUNDED: ++bounded; break;
                    default: return l;
                }
                if (OP(it) != OP_MUL) break;
                it = B(it);
            }
            if (zeros && infs) {
                limval r = lim_make(LIM_UNKNOWN, 0);
                bool log_on_top = contains_log(zero_part) && !contains_log(inf_part);
                if (den_part != N1) r = lim_quotient(num_part, den_part);
                if (r.kind == LIM_UNKNOWN && !log_on_top) r = lim_quotient(inf_part, pw(zero_part, NM1));
                if (r.kind == LIM_UNKNOWN) r = lim_quotient(zero_part, pw(inf_part, NM1));
                if (r.kind == LIM_FINITE) r.value = mul(r.value, prod);
                return r;
            }
            if (zeros) return lim_make(LIM_FINITE, N0);
            if (infs) {
                if (bounded) return lim_make(LIM_UNKNOWN, 0);
                return lim_make(unsigned_inf ? LIM_INF : sign > 0 ? LIM_POS_INF : LIM_NEG_INF, 0);
            }
            return lim_make(bounded ? LIM_BOUNDED : LIM_FINITE, prod);
        }
        case OP_POW: {
            limval lb = lim_eval(A(n)), le = lim_eval(B(n));
            if (lb.kind == LIM_UNKNOWN || le.kind == LIM_UNKNOWN) return lim_make(LIM_UNKNOWN, 0);
            bool b_zero = lb.kind == LIM_FINITE && lb.value == N0, e_zero = le.kind == LIM_FINITE && le.value == N0;
            bool b_one = lb.kind == LIM_FINITE && lb.value == N1;
            if ((b_one && lim_infinite(le.kind)) || (b_zero && e_zero) || (lim_infinite(lb.kind) && e_zero) ||
                (lb.kind == LIM_FINITE && le.kind == LIM_BOUNDED)) {
                set_method("e^(lim g*ln f)");
                limval l = lim_eval(mul(B(n), fn(FN_LN, A(n))));
                if (l.kind == LIM_FINITE) return lim_make(LIM_FINITE, pw(NE, l.value));
                if (l.kind == LIM_POS_INF) return lim_make(LIM_POS_INF, 0);
                if (l.kind == LIM_NEG_INF) return lim_make(LIM_FINITE, N0);
                return lim_make(LIM_UNKNOWN, 0);
            }
            if (lb.kind == LIM_FINITE && le.kind == LIM_FINITE) {
                float e = sign_of(le.value);
                if (b_zero && e < 0) return lim_make(LIM_INF, 0);
                return lim_make(LIM_FINITE, pw(lb.value, le.value));
            }
            if (lb.kind == LIM_FINITE && lim_infinite(le.kind)) {
                float b = sign_of(lb.value);
                if (b < 0) return lim_make(LIM_UNKNOWN, 0);
                bool grows = (b > 1) == (le.kind == LIM_POS_INF);
                return grows ? lim_make(LIM_POS_INF, 0) : lim_make(LIM_FINITE, N0);
            }
            if (lim_infinite(lb.kind) && le.kind == LIM_FINITE) {
                float e = sign_of(le.value);
                if (e < 0) return lim_make(LIM_FINITE, N0);
                if (lb.kind == LIM_NEG_INF && is_int(le.value) && (X(le.value) & 1)) return lim_make(LIM_NEG_INF, 0);
                return lim_make(lb.kind == LIM_INF ? LIM_INF : LIM_POS_INF, 0);
            }
            if (lim_infinite(lb.kind) && lim_infinite(le.kind))
                return le.kind == LIM_NEG_INF ? lim_make(LIM_FINITE, N0) : lim_make(LIM_POS_INF, 0);
            if (lb.kind == LIM_BOUNDED && le.kind == LIM_FINITE) return lim_make(LIM_BOUNDED, 0);
            return lim_make(LIM_UNKNOWN, 0);
        }
        case OP_FN: {
            limval la = lim_eval(A(n));
            uint8_t f = (uint8_t)Y(n);
            if (la.kind == LIM_FINITE) {
                nid r = fn(f, la.value);
                if (r && r != NUNDEF) return lim_make(LIM_FINITE, r);
                if (f == FN_LN && la.value == N0) return lim_make(LIM_NEG_INF, 0);
                return lim_make(LIM_INF, 0);
            }
            if (la.kind == LIM_BOUNDED) return (f == FN_SIN || f == FN_COS || f == FN_ATAN || f == FN_TANH)
                                                   ? lim_make(LIM_BOUNDED, 0) : lim_make(LIM_UNKNOWN, 0);
            if (la.kind == LIM_POS_INF || la.kind == LIM_NEG_INF) {
                bool positive = la.kind == LIM_POS_INF;
                switch (f) {
                    case FN_SIN: case FN_COS: return lim_make(LIM_BOUNDED, 0);
                    case FN_ATAN: return lim_make(LIM_FINITE, mul(positive ? NHALF : num(-1, 2), NPI));
                    case FN_TANH: return lim_make(LIM_FINITE, positive ? N1 : NM1);
                    case FN_LN: return positive ? lim_make(LIM_POS_INF, 0) : lim_make(LIM_UNKNOWN, 0);
                    case FN_ABS: case FN_COSH: return lim_make(LIM_POS_INF, 0);
                    case FN_SINH: return la;
                    default: return lim_make(LIM_UNKNOWN, 0);
                }
            }
            if (la.kind == LIM_INF && (f == FN_ABS || f == FN_LN)) return lim_make(LIM_POS_INF, 0);
            return lim_make(LIM_UNKNOWN, 0);
        }
        default:
            return lim_make(LIM_UNKNOWN, 0);
    }
}

/* Limit of n as v -> point; NUNDEF if it does not exist, an OP_INF node for +-inf, 0 if unknown. */
static nid limit_of(nid n, nid v, nid point) {
    lim_var = v;
    lim_point = point;
    lim_depth = 0;
    limval l = lim_eval(n);
    switch (l.kind) {
        case LIM_FINITE: return simplify(l.value);
        case LIM_POS_INF: return inf_node(1);
        case LIM_NEG_INF: return inf_node(-1);
        case LIM_INF: {
            if (OP(point) == OP_INF) return 0;
            bool ok1, ok2;
            float p = sign_of(point), h = 1e-3f * (1.0f + fabsf(p));
            float left = fval(n, v, p - h, &ok1), right = fval(n, v, p + h, &ok2);
            if (ok1 && ok2 && (left > 0) == (right > 0)) return inf_node(right > 0 ? 1 : -1);
            if (ok2 && !ok1) return inf_node(right > 0 ? 1 : -1);
            if (ok1 && !ok2) return inf_node(left > 0 ? 1 : -1);
            return NUNDEF;
        }
        case LIM_BOUNDED: return NUNDEF;
        default: break;
    }
    /* numeric estimate, kept only when it settles and is recognised as an exact constant */
    float est[3];
    bool at_inf = OP(point) == OP_INF, ok = true;
    float p = at_inf ? 0 : sign_of(point);
    for (uint8_t k = 0; k < 3 && ok; ++k) {
        float h = k == 0 ? 1e-2f : k == 1 ? 1e-3f : 1e-4f;
        float x = at_inf ? (float)X(point) / h : p + h;
        est[k] = fval(n, v, x, &ok);
    }
    if (!ok || fabsf(est[2] - est[1]) > 1e-3f * (1.0f + fabsf(est[2]))) return 0;
    nid known = recognise_constant(est[2]);
    if (known) set_method("numeric, recognised");
    return known;
}

static nid cmd_limit(void) {
    nid f = parse_arg(0), point = arg_count > 1 ? parse_arg(1) : N0;
    if (!f || !point) return 0;
    nid v = main_var(f);
    if (arg_count > 2) { /* lim f,x,a */
        v = point;
        point = parse_arg(2);
    }
    if (OP(point) == OP_VAR) return cas_fail("use lim f,a");
    nid r = limit_of(f, v, point);
    if (!r && !cas_error) return cas_fail("limit not found");
    if (r == NUNDEF) return cas_fail("does not exist");
    return r;
}

/* ---- Taylor series: c_k = lim f^(k)/k! ---- */

static nid cmd_series(void) {
    nid f = parse_arg(0);
    if (!f) return 0;
    nid v = main_var(f), a = N0, order = parse_arg(arg_count > 2 ? 2 : 1);
    if (arg_count > 2) a = parse_arg(1);
    if (!order || !is_int(order) || X(order) < 0 || X(order) > 10) return cas_fail("order must be 0..10");
    int32_t n = X(order);
    nid roots_kept[2] = {f, N0}; /* current derivative, sum so far */
    nid shift = sub(v, a);
    rat factorial = {1, 1};
    uint8_t len = 0;
    for (int32_t k = 0; k <= n && !cas_error; ++k) {
        if (k) factorial = rat_mul(factorial, (rat){k, 1});
        nid c = limit_of(roots_kept[0], v, a);
        if (!c || c == NUNDEF || OP(c) == OP_INF) return cas_fail("no Taylor series here");
        nid term = mul(dvd(c, num_rat(factorial)), pw(shift, inum(k)));
        if (term && term != N0) {
            if (len && !negative_leading(term)) co_out[len++] = '+', co_out[len] = 0;
            if (!print_node_into(term, co_out, &len, co_cap)) return cas_fail("result too long");
        }
        if (k < n) roots_kept[0] = diff(roots_kept[0], v);
        if (cas_node_count > CAS_NODE_CAP * 2 / 3) {
            int32_t code = X(v);
            nid keep[3] = {roots_kept[0], shift, a};
            cas_compact(keep, 3);
            roots_kept[0] = keep[0];
            shift = keep[1];
            a = keep[2];
            v = var_node(code);
        }
    }
    if (!len) {
        co_out[0] = '0';
        co_out[1] = 0;
        len = 1;
    }
    co_len = len;
    set_method("Taylor coefficients f^(k)(a)/k!");
    return N1; /* printed already */
}

/* ---- differential equations ---- */

static nid ode_y, ode_y1, ode_y2;

static nid without_unknowns(nid e) { return replace(replace(replace(e, ode_y2, N0), ode_y1, N0), ode_y, N0); }

/* y(a)=b or y'(a)=b: returns the equation sol^(k)(a) - b in the unknown constants. */
static nid initial_condition(uint8_t i, nid general) {
    const char *s = arg_text[i], *end = s + arg_len[i];
    while (*s == ' ') ++s;
    if (*s != 'y') return cas_fail("conditions look like y(0)=1");
    ++s;
    nid f = general;
    while (*s == '\'') {
        f = diff(f, XV);
        ++s;
    }
    const char *close = memchr(s, ')', (size_t)(end - s)), *eq = memchr(s, '=', (size_t)(end - s));
    if (*s != '(' || !close || !eq || eq < close) return cas_fail("conditions look like y(0)=1");
    nid at = parse_text(s + 1, (size_t)(close - s - 1)), value = parse_text(eq + 1, (size_t)(end - eq - 1));
    return expand(sub(replace(f, XV, at), value));
}

/* Solves the conditions for the constants (one or two unknowns, Cramer's rule on expressions). */
static nid apply_conditions(nid general, nid c1, nid c2) {
    uint8_t conditions = arg_count - 1;
    if (!conditions) return general;
    nid e1 = initial_condition(1, general);
    if (!e1) return 0;
    if (!c2 || conditions == 1) {
        nid a = diff(e1, c1), b = replace(e1, c1, N0);
        if (a == N0) return cas_fail("condition does not fix the constant");
        return replace(general, c1, neg(dvd(b, a)));
    }
    nid e2 = initial_condition(2, general);
    if (!e2) return 0;
    nid a11 = diff(e1, c1), a12 = diff(e1, c2), a21 = diff(e2, c1), a22 = diff(e2, c2);
    nid b1 = neg(replace(replace(e1, c1, N0), c2, N0)), b2 = neg(replace(replace(e2, c1, N0), c2, N0));
    nid det = simplify(sub(mul(a11, a22), mul(a12, a21)));
    if (det == N0) return cas_fail("conditions do not fix the constants");
    nid k1 = simplify(dvd(sub(mul(b1, a22), mul(a12, b2)), det)), k2 = simplify(dvd(sub(mul(a11, b2), mul(b1, a21)), det));
    return replace(replace(general, c1, k1), c2, k2);
}

static bool out_solution(nid y) {
    y = simplify(y);
    if (!y || cas_error) return false;
    return out_str("y=") && out_value(y);
}

static nid strip_abs(nid n) {
    switch (OP(n)) {
        case OP_ADD: return add(strip_abs(A(n)), strip_abs(B(n)));
        case OP_MUL: return mul(strip_abs(A(n)), strip_abs(B(n)));
        case OP_FN: return Y(n) == FN_ABS ? strip_abs(A(n)) : fn((uint8_t)Y(n), strip_abs(A(n)));
        default: return n;
    }
}

static bool run_ode(void) {
    nid e = arg_count ? expand(parse_equation(arg_text[0], arg_len[0])) : cas_fail("missing equation");
    if (!e) return false;
    ode_y = var_node('y');
    ode_y1 = var_node('y' + VAR_DERIVATIVE_STEP);
    ode_y2 = var_node('y' + 2 * VAR_DERIVATIVE_STEP);
    nid v = XV, a2 = diff(e, ode_y2), a1 = diff(e, ode_y1), a0 = diff(e, ode_y);
    nid f = neg(without_unknowns(e));
    if (!f) return false;
    bool linear = !depends_on(a2, ode_y) && !depends_on(a1, ode_y) && !depends_on(a0, ode_y) &&
                  !depends_on(a1, ode_y1) && !depends_on(a2, ode_y2);
    if (a2 == N0 && a1 != N0) {
        nid C = var_node('C');
        if (linear) {
            /* y' + p y = q: integrating factor mu = e^(int p) */
            nid p = simplify(dvd(a0, a1)), q = simplify(dvd(f, a1));
            nid P = integrate(p, v);
            if (!P) return cas_fail("no integrating factor found");
            P = strip_abs(P); /* e^(ln|x|) -> x: the sign goes into the constant */
            nid mu = pw(NE, P), I = integrate(simplify(expand(mul(mu, q))), v);
            if (!I) return cas_fail("integral not found");
            set_method("integrating factor");
            return out_solution(apply_conditions(expand(dvd(add(I, C), mu)), C, 0));
        }
        /* separable: y' = g(x) h(y) */
        nid F = isolate_one(e, ode_y1, N0), g = N1, h = N1;
        if (!F) return cas_fail("cannot solve for y'");
        for (nid it = F;;) {
            nid t = OP(it) == OP_MUL ? A(it) : it;
            if (depends_on(t, v) && depends_on(t, ode_y)) return cas_fail("not separable");
            if (depends_on(t, ode_y)) h = mul(h, t);
            else g = mul(g, t);
            if (OP(it) != OP_MUL) break;
            it = B(it);
        }
        nid G = integrate(pw(h, NM1), ode_y), H = integrate(g, v);
        if (!G || !H) return cas_fail("integral not found");
        set_method("separation of variables");
        nid y = 0;
        if (G == ln_abs(ode_y)) y = mul(C, pw(NE, H));
        else y = isolate_one(sub(G, add(H, C)), ode_y, N0);
        if (y) return out_solution(apply_conditions(y, C, 0));
        return out_node(G) && out_str("=") && out_node(add(H, C));
    }
    if (a2 == N0 || !linear || !is_num(a2) || !is_num(a1) || !is_num(a0))
        return cas_fail("need linear, constant coefficients");
    /* a2 r^2 + a1 r + a0 = 0 */
    rat A2 = rat_val(a2), A1 = rat_val(a1), A0 = rat_val(a0);
    rat disc = rat_sub(rat_mul(A1, A1), rat_mul((rat){4, 1}, rat_mul(A2, A0)));
    nid re = num_rat(rat_div(rat_sub((rat){0, 1}, A1), rat_mul((rat){2, 1}, A2)));
    nid half = dvd(sqrt_of(num_rat(disc.p < 0 ? rat_sub((rat){0, 1}, disc) : disc)), num_rat(rat_mul((rat){2, 1}, A2)));
    nid y1, y2;
    if (disc.p > 0) {
        y1 = pw(NE, mul(add(re, half), v));
        y2 = pw(NE, mul(sub(re, half), v));
    } else if (disc.p == 0) {
        y1 = pw(NE, mul(re, v));
        y2 = mul(v, y1);
    } else {
        nid g = pw(NE, mul(re, v));
        y1 = mul(g, fn(FN_COS, mul(half, v)));
        y2 = mul(g, fn(FN_SIN, mul(half, v)));
    }
    nid Ac = var_node('A'), Bc = var_node('B');
    nid y = add(mul(Ac, y1), mul(Bc, y2));
    set_method("characteristic equation");
    if (f != N0) {
        /* variation of parameters */
        nid wr = simplify(expand(sub(mul(y1, diff(y2, v)), mul(diff(y1, v), y2))));
        nid g = dvd(f, a2);
        nid I1 = integrate(simplify(expand(dvd(mul(y2, g), wr))), v);
        nid I2 = integrate(simplify(expand(dvd(mul(y1, g), wr))), v);
        if (!I1 || !I2) return cas_fail("particular solution not found");
        y = add(y, expand(sub(mul(y2, I2), mul(y1, I1))));
        set_method("variation of parameters");
    }
    return out_solution(apply_conditions(expand(y), Ac, Bc));
}

/* ---- definite integrals ---- */

static nid num_f, num_v;
static bool num_bad;

static float f_at(float x) {
    bool ok;
    float y = fval(num_f, num_v, x, &ok);
    if (!ok) num_bad = true;
    return ok ? y : 0;
}

/* 5-point Gauss-Legendre on [a,b]: never evaluates the endpoints. */
static float gauss5(float a, float b) {
    static const float xs[3] = {0.0f, 0.538469310f, 0.906179846f}, ws[3] = {0.568888889f, 0.478628670f, 0.236926885f};
    float m = 0.5f * (a + b), h = 0.5f * (b - a), s = ws[0] * f_at(m);
    for (uint8_t i = 1; i < 3; ++i) s += ws[i] * (f_at(m - h * xs[i]) + f_at(m + h * xs[i]));
    return s * h;
}

static float adaptive(float a, float b, float whole, uint8_t depth) {
    float m = 0.5f * (a + b), l = gauss5(a, m), r = gauss5(m, b);
    if (!depth || fabsf(l + r - whole) < 2e-6f * (1.0f + fabsf(l + r))) return l + r;
    return adaptive(a, m, l, depth - 1) + adaptive(m, b, r, depth - 1);
}

static float integrate_finite(float a, float b) { return adaptive(a, b, gauss5(a, b), 9); }

/* Integral over [a, inf): chunks, then repeated averaging of the partial sums when they oscillate. */
static float integrate_to_infinity(float a, bool oscillating) {
    float chunk = oscillating ? 3.14159265f : 2.0f, sums[16], total = 0;
    uint8_t n = 0, small = 0;
    for (uint8_t k = 0; k < 60; ++k) {
        float piece = integrate_finite(a + chunk * k, a + chunk * (k + 1));
        total += piece;
        if (num_bad) return 0;
        if (fabsf(piece) < 1e-7f * (1.0f + fabsf(total))) {
            if (++small >= 3) return total;
        } else {
            small = 0;
        }
        if (k >= 44) sums[n++] = total;
    }
    if (!oscillating) {
        num_bad = true;
        return 0;
    }
    for (uint8_t level = n - 1; level > 0; --level)
        for (uint8_t i = 0; i < level; ++i) sums[i] = 0.5f * (sums[i] + sums[i + 1]);
    return sums[0];
}

static bool has_trig(nid n) {
    if (OP(n) == OP_FN && Y(n) <= FN_TAN) return true;
    if (OP(n) == OP_ADD || OP(n) == OP_MUL || OP(n) == OP_POW) return has_trig(A(n)) || has_trig(B(n));
    return OP(n) == OP_FN && has_trig(A(n));
}

static float numeric_integral(nid f, nid v, nid a, nid b, bool *ok) {
    num_bad = false;
    num_v = v;
    bool osc = has_trig(f);
    float lo = OP(a) == OP_INF ? 0 : sign_of(a), hi = OP(b) == OP_INF ? 0 : sign_of(b), r;
    if (OP(a) != OP_INF && OP(b) != OP_INF) {
        num_f = f;
        r = integrate_finite(lo, hi);
    } else {
        float upper = 0, lower = 0;
        if (OP(b) == OP_INF) {
            num_f = X(b) > 0 ? f : replace(f, v, neg(v));
            float start = OP(a) == OP_INF ? 0 : (X(b) > 0 ? lo : -lo);
            upper = integrate_to_infinity(start, osc);
            if (X(b) < 0) upper = -upper;
        }
        if (OP(a) == OP_INF) {
            num_f = X(a) < 0 ? replace(f, v, neg(v)) : f;
            float start = OP(b) == OP_INF ? 0 : (X(a) < 0 ? -hi : hi);
            lower = integrate_to_infinity(start, osc);
            if (X(a) > 0) lower = -lower;
        }
        r = upper + lower;
    }
    *ok = !num_bad && r == r;
    return r;
}

/* A decimal that is a small rational multiple of a common constant, recognised to about 6 digits. */
static nid recognise_constant(float x) {
    nid consts[7] = {N1, NPI, sqrt_of(NPI), sqrt_of(inum(2)), sqrt_of(inum(3)), NE, fn(FN_LN, inum(2))};
    for (uint8_t c = 0; c < 7; ++c) {
        float r = x / sign_of(consts[c]);
        for (int32_t q = 1; q <= 12; ++q) {
            float p = r * q;
            int32_t pi = (int32_t)(p + (p < 0 ? -0.5f : 0.5f));
            if (pi == 0 || pi > 99 || pi < -99) continue;
            if (fabsf(p - pi) < 2e-5f * (fabsf(p) + 1.0f)) return mul(num(pi, q), consts[c]);
        }
    }
    return 0;
}

/* Points of [a,b] where a denominator or a log argument of f is zero, found by sign changes on a grid. Returns
   true if F has no finite limit at one of them (the integral diverges there). */
static bool singular_point_inside(nid f, nid v, nid a, nid b, nid F) {
    if (OP(a) == OP_INF || OP(b) == OP_INF) return false;
    float lo = sign_of(a), hi = sign_of(b);
    unsigned int base = cas_list_sp;
    candidate_count = 0;
    collect_candidates(f, v);
    unsigned int end = cas_list_sp;
    bool diverges = false;
    for (unsigned int i = base; i < end && !diverges; ++i) {
        nid u = W.list[i], g;
        if (is_reciprocal_power(u)) g = A(u);
        else if (OP(u) == OP_FN && Y(u) == FN_LN) g = A(u);
        else continue;
        bool ok0, ok1;
        float x0 = lo, y0 = fval(g, v, x0, &ok0);
        for (uint8_t k = 1; k <= 64 && !diverges; ++k) {
            float x1 = lo + (hi - lo) * k / 64, y1 = fval(g, v, x1, &ok1);
            if (ok0 && ok1 && (y0 == 0 || (y0 < 0) != (y1 < 0))) {
                float l = x0, r = x1;
                for (uint8_t it = 0; it < 30 && y0 != 0; ++it) {
                    float m = 0.5f * (l + r), ym = fval(g, v, m, &ok1);
                    if ((ym < 0) == (y0 < 0)) l = m;
                    else r = m;
                }
                float s = y0 == 0 ? x0 : 0.5f * (l + r);
                nid point = recognise_constant(s);
                if (fabsf(s) < 1e-6f) point = N0;
                if (point) {
                    nid L = limit_of(F, v, point);
                    if (!L || L == NUNDEF || OP(L) == OP_INF) diverges = true;
                }
            }
            x0 = x1;
            y0 = fval(g, v, x0, &ok0);
        }
    }
    cas_list_sp = base;
    return diverges;
}

static nid cmd_integrate(void) {
    nid f = parse_arg(0);
    if (!f) return 0;
    nid v = main_var(f);
    uint8_t bound = 1;
    if (arg_count == 2 && arg_len[1] && arg_len[1] <= 2) { /* "int f, t": the variable */
        nid w = parse_arg(1);
        if (w && OP(w) == OP_VAR) {
            v = w;
            bound = 2;
        }
    }
    if (arg_count <= bound) {
        nid F = integrate(f, v);
        if (!F && !cas_error) return cas_fail("no elementary antiderivative found");
        return F ? simplify(F) : 0;
    }
    nid a, b;
    if (arg_count - bound == 1) { /* int f, b means from 0 to b */
        a = N0;
        b = parse_arg(bound);
    } else {
        a = parse_arg(bound);
        b = parse_arg(bound + 1);
    }
    if (!a || !b) return 0;
    bool ok;
    float approx = numeric_integral(f, v, a, b, &ok);
    const char *saved = attempt_begin();
    nid F = integrate(f, v), exact = 0;
    if (F) {
        /* F must have a finite limit at every point of [a,b] where f blows up */
        if (singular_point_inside(f, v, a, b, F)) return cas_fail("integral diverges");
        nid Fb = limit_of(F, v, b), Fa = limit_of(F, v, a);
        if (Fb && Fa && (OP(Fb) == OP_INF || OP(Fa) == OP_INF)) return cas_fail("integral diverges");
        if (Fb && Fa && !contains_bad(Fb) && !contains_bad(Fa)) exact = simplify(sub(Fb, Fa));
    }
    if (!attempt_end(saved)) exact = 0;
    if (exact) {
        bool ok2;
        float e = fval(exact, 0, 0, &ok2);
        /* the antiderivative may jump inside [a,b] (a pole or a branch): trust the numeric value then */
        if (!ok2 || (ok && fabsf(e - approx) > 1e-2f * (1.0f + fabsf(approx)))) exact = 0;
        else set_method("F(b)-F(a)");
    }
    if (exact) return exact;
    cas_method[0] = '\0';
    if (!ok) return cas_fail("integral diverges or has a singularity");
    nid known = recognise_constant(approx);
    if (known) {
        set_method("numeric, recognised");
        return known;
    }
    set_method("numeric");
    char b2[20];
    format_float(b2, sizeof(b2), approx);
    out_str(b2);
    snprintf(cas_exact, sizeof(cas_exact), "%s", b2);
    return N1; /* already printed: the caller sees co_len > 0 */
}

static nid cmd_diff(void) {
    nid f = parse_arg(0);
    if (!f) return 0;
    nid v = main_var(f);
    int32_t order = 1;
    for (uint8_t i = 1; i < arg_count; ++i) {
        nid w = parse_arg(i);
        if (w && OP(w) == OP_VAR) v = w;
        else if (w && is_int(w) && X(w) >= 0 && X(w) <= 12) order = X(w);
        else return cas_fail("use diff f[,x][,n]");
    }
    for (int32_t k = 0; k < order && f; ++k) f = simplify(diff(f, v));
    return f;
}

static nid factored_poly(const poly *p, nid v) {
    if (!poly_factor(p)) return 0;
    nid r = num_rat(factor_content);
    for (uint8_t i = 0; i < factor_count && r; ++i) r = mul(r, pw(node_from_poly(&W.factors[i], v), inum(factor_mult[i])));
    return r;
}

static nid cmd_factor(void) {
    nid f = parse_arg(0);
    if (!f) return 0;
    nid v = main_var(f);
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new();
    nid r = f;
    if (ratfun(f, v, N, D) && N->deg >= 0) {
        set_method("rational roots");
        r = factored_poly(N, v);
        if (r && D->deg > 0) r = dvd(r, factored_poly(D, v));
    }
    poly_sp = mark;
    return r;
}

static nid cmd_partial_fractions(void) {
    nid f = parse_arg(0);
    if (!f) return 0;
    nid v = main_var(f);
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new(), *Q = poly_new(), *g = poly_new();
    nid r = 0;
    if (!ratfun(f, v, N, D)) cas_fail("not a rational function");
    else if (pf_solve(N, D, Q)) {
        r = node_from_poly(Q, v);
        for (uint8_t i = 0; i < factor_count && r; ++i) {
            nid fv = node_from_poly(&W.factors[i], v);
            for (uint8_t k = 1; k <= factor_mult[i]; ++k) {
                pf_numerator(i, k, g);
                r = add(r, dvd(node_from_poly(g, v), pw(fv, inum(k))));
            }
        }
        set_method("partial fractions");
    } else if (!cas_error) {
        cas_fail("cannot split");
    }
    poly_sp = mark;
    return r;
}
