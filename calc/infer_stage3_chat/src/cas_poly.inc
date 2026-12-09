/* cas_poly.inc: dense polynomials with exact rational coefficients (degree <= PDEG), rational functions,
   rational roots, factoring over the rationals and numeric real roots. Included by stage3_cas.c only.
   Polynomials live in a small pool used like a stack: a function saves poly_sp and restores it on return. */

/* Some operations are attempts (a rule may not apply). An overflow inside an attempt must not poison the
   whole command, so attempts restore the error state; running out of nodes stays fatal. */
static const char *attempt_begin(void) { return cas_error; }
static bool attempt_end(const char *saved) {
    if (cas_error && !saved && cas_node_count < CAS_NODE_CAP && cas_error[0] != 't') {
        cas_error = 0;
        return false;
    }
    return !cas_error;
}

static poly *poly_new(void) {
    if (poly_sp >= POLY_POOL) {
        cas_fail("expression too deep");
        return &W.polys[POLY_POOL - 1];
    }
    poly *p = &W.polys[poly_sp++];
    p->deg = -1;
    return p;
}

static void poly_trim(poly *p) {
    while (p->deg >= 0 && p->c[p->deg].p == 0) --p->deg;
}

static void poly_const(poly *p, rat v) {
    p->deg = 0;
    p->c[0] = v;
    poly_trim(p);
}
static void poly_one(poly *p) { poly_const(p, (rat){1, 1}); }

static void poly_add_term(poly *p, int32_t k, rat v) {
    if (k > PDEG) {
        cas_fail("degree too high");
        return;
    }
    while (p->deg < k) {
        ++p->deg;
        p->c[p->deg].p = 0;
        p->c[p->deg].q = 1;
    }
    p->c[k] = rat_add(p->c[k], v);
    poly_trim(p);
}

static void poly_add_scaled(poly *r, const poly *a, rat s) {
    for (int8_t i = 0; i <= a->deg; ++i) poly_add_term(r, i, rat_mul(a->c[i], s));
}

/* a *= b in place (b must differ from a): coefficient k only reads a[0..k], so go from the top down. */
static void poly_mul_into(poly *a, const poly *b) {
    if (a->deg < 0 || b->deg < 0) {
        a->deg = -1;
        return;
    }
    int8_t top = (int8_t)(a->deg + b->deg);
    if (top > PDEG) {
        cas_fail("degree too high");
        return;
    }
    for (int8_t k = top; k >= 0 && !cas_error; --k) {
        rat s = {0, 1};
        for (int8_t j = 0; j <= b->deg; ++j)
            if (k - j >= 0 && k - j <= a->deg) s = rat_add(s, rat_mul(a->c[k - j], b->c[j]));
        a->c[k] = s;
    }
    a->deg = top;
    poly_trim(a);
}

static void poly_divmod(const poly *n, const poly *d, poly *q, poly *r) { /* q differs from n, d; r may be n */
    *r = *n;
    q->deg = -1;
    if (d->deg < 0) {
        cas_fail("division by zero");
        return;
    }
    while (r->deg >= d->deg && !cas_error) {
        int8_t k = (int8_t)(r->deg - d->deg), top = r->deg;
        rat f = rat_div(r->c[top], d->c[d->deg]);
        poly_add_term(q, k, f);
        for (int8_t i = 0; i < d->deg; ++i) r->c[i + k] = rat_sub(r->c[i + k], rat_mul(f, d->c[i]));
        r->c[top].p = 0;
        r->c[top].q = 1;
        poly_trim(r);
    }
}

static void poly_scale(poly *p, rat s) {
    for (int8_t i = 0; i <= p->deg; ++i) p->c[i] = rat_mul(p->c[i], s);
}

static void poly_monic(poly *p) {
    if (p->deg >= 0) poly_scale(p, rat_div((rat){1, 1}, p->c[p->deg]));
}

static void poly_gcd(poly *g, const poly *a, const poly *b) {
    uint8_t mark = poly_sp;
    poly *x = poly_new(), *y = poly_new(), *q = poly_new();
    *x = *a;
    *y = *b;
    while (y->deg >= 0 && !cas_error) {
        poly_divmod(x, y, q, x);
        poly *t = x;
        x = y;
        y = t;
    }
    *g = *x;
    poly_monic(g);
    poly_sp = mark;
}

static void poly_deriv(poly *r, const poly *a) {
    r->deg = -1;
    for (int8_t i = 1; i <= a->deg; ++i) poly_add_term(r, i - 1, rat_mul(a->c[i], (rat){i, 1}));
}

static rat poly_eval(const poly *p, rat x) {
    rat s = {0, 1};
    for (int8_t i = p->deg; i >= 0; --i) s = rat_add(rat_mul(s, x), p->c[i]);
    return s;
}

static float poly_eval_float(const poly *p, float x) {
    float s = 0;
    for (int8_t i = p->deg; i >= 0; --i) s = s * x + (float)p->c[i].p / (float)p->c[i].q;
    return s;
}

/* n must be expanded. False when n is not a polynomial in v with rational coefficients. */
static bool poly_from_node(nid n, nid v, poly *p) {
    p->deg = -1;
    for (nid it = n;;) {
        nid t = OP(it) == OP_ADD ? A(it) : it;
        nid rest = term_rest(t);
        int32_t k;
        if (rest == N1) k = 0;
        else if (rest == v) k = 1;
        else if (OP(rest) == OP_POW && A(rest) == v && is_int(B(rest)) && X(B(rest)) > 0) k = X(B(rest));
        else return false;
        if (k > PDEG) return false;
        poly_add_term(p, k, rat_val(term_coef(t)));
        if (OP(it) != OP_ADD) break;
        it = B(it);
    }
    return !cas_error;
}

static nid node_from_poly(const poly *p, nid v) {
    nid r = N0;
    for (int8_t i = p->deg; i >= 0; --i)
        if (p->c[i].p) r = add(r, mul(num_rat(p->c[i]), pw(v, inum(i))));
    return r;
}

/* Divides N and D by their gcd and makes D monic. */
static void poly_reduce_pair(poly *N, poly *D) {
    uint8_t mark = poly_sp;
    poly *g = poly_new();
    poly_gcd(g, N, D);
    poly *q = poly_new();
    if (g->deg > 0) {
        poly_divmod(N, g, q, N);
        *N = *q;
        poly_divmod(D, g, q, D);
        *D = *q;
    }
    if (D->deg >= 0) {
        rat l = rat_div((rat){1, 1}, D->c[D->deg]);
        poly_scale(N, l);
        poly_scale(D, l);
    }
    poly_sp = mark;
}

/* n = N/D with polynomials in v (reduced, D monic). False when n is not a rational function of v.
   Uses two pool entries per nesting level. */
static bool ratfun(nid n, nid v, poly *N, poly *D) {
    poly_one(D);
    if (!depends_on(n, v)) {
        if (OP(n) != OP_NUM) return false;
        poly_const(N, rat_val(n));
        return true;
    }
    if (n == v) {
        N->deg = -1;
        poly_add_term(N, 1, (rat){1, 1});
        return true;
    }
    uint8_t mark = poly_sp, op = OP(n);
    bool ok = true;
    poly *tn = poly_new(), *td = poly_new();
    if (op == OP_ADD || op == OP_MUL) {
        if (op == OP_ADD) N->deg = -1;
        else poly_one(N);
        for (nid it = n; ok && !cas_error;) {
            nid t = OP(it) == op ? A(it) : it;
            if (!ratfun(t, v, tn, td)) {
                ok = false;
                break;
            }
            if (op == OP_ADD) { /* N/D + tn/td = (N td + tn D) / (D td) */
                poly_mul_into(N, td);
                poly_mul_into(tn, D);
                poly_add_scaled(N, tn, (rat){1, 1});
            } else {
                poly_mul_into(N, tn);
            }
            poly_mul_into(D, td);
            poly_reduce_pair(N, D);
            if (OP(it) != op) break;
            it = B(it);
        }
    } else if (op == OP_POW && is_int(B(n)) && X(B(n)) >= -PDEG && X(B(n)) <= PDEG) {
        int32_t k = X(B(n));
        if (!ratfun(A(n), v, tn, td)) ok = false;
        else {
            if (k < 0) {
                poly *t = tn;
                tn = td;
                td = t;
                k = -k;
            }
            poly_one(N);
            for (int32_t i = 0; i < k && !cas_error; ++i) {
                poly_mul_into(N, tn);
                poly_mul_into(D, td);
            }
            poly_reduce_pair(N, D);
        }
    } else {
        ok = false;
    }
    poly_sp = mark;
    return ok && !cas_error;
}

/* ---- integer coefficients, rational roots, factoring ---- */

static int64_t lcm64(int64_t a, int64_t b) { return a / gcd64(a, b) * b; }

/* Scales p to integer coefficients with gcd 1 and a positive leading coefficient; content gets p / result. */
static bool poly_make_primitive(poly *p, rat *content) {
    if (p->deg < 0) return false;
    int64_t L = 1, g = 0;
    for (int8_t i = 0; i <= p->deg; ++i) {
        L = lcm64(L, p->c[i].q);
        if (L > 0x7fffffffLL) return false;
    }
    for (int8_t i = 0; i <= p->deg; ++i) g = gcd64(g, (int64_t)p->c[i].p * (L / p->c[i].q));
    if (p->c[p->deg].p < 0) g = -g;
    *content = rat_mk(g, L);
    poly_scale(p, rat_div((rat){1, 1}, *content));
    return !cas_error;
}

static bool try_rational_root(const poly *p, rat r) {
    float x = (float)r.p / (float)r.q, size = 0, xi = 1;
    for (int8_t i = 0; i <= p->deg; ++i) {
        size += fabsf((float)p->c[i].p / (float)p->c[i].q * xi);
        xi *= x;
    }
    if (fabsf(poly_eval_float(p, x)) > 1e-3f * (size + 1.0f)) return false;
    const char *saved = attempt_begin();
    rat value = poly_eval(p, r);
    return attempt_end(saved) && value.p == 0;
}

/* Distinct rational roots of a polynomial with integer coefficients (candidates p/q, p | a0, q | an). */
static uint8_t poly_rational_roots(const poly *p, rat *roots, uint8_t max_roots) {
    uint8_t count = 0;
    int8_t lo = 0;
    while (lo < p->deg && p->c[lo].p == 0) ++lo;
    if (lo > 0) roots[count++] = (rat){0, 1};
    if (p->deg - lo < 1) return count;
    int32_t a0 = p->c[lo].p, an = p->c[p->deg].p;
    if (a0 < 0) a0 = -a0;
    if (an < 0) an = -an;
    for (int32_t dq = 1; dq <= an && count < max_roots; ++dq) {
        if (an % dq) continue;
        for (int32_t d = 1; (int64_t)d * d <= a0 && count < max_roots; ++d) {
            if (a0 % d) continue;
            int32_t pair[2] = {d, a0 / d};
            for (uint8_t k = 0; k < 2; ++k) {
                if (k == 1 && pair[1] == pair[0]) break;
                if (gcd64(pair[k], dq) != 1) continue;
                for (int8_t sign = 1; sign >= -1; sign -= 2) {
                    rat r = {sign * pair[k], dq};
                    if (count < max_roots && try_rational_root(p, r)) roots[count++] = r;
                }
            }
        }
    }
    return count;
}

static rat factor_content;
static uint8_t factor_count;
static uint8_t factor_mult[CAS_MAX_FACTORS];

static void add_factor(const poly *f, uint8_t mult) {
    if (factor_count >= CAS_MAX_FACTORS) {
        cas_fail("too many factors");
        return;
    }
    W.factors[factor_count] = *f;
    factor_mult[factor_count++] = mult;
}

/* Complex roots of p by Durand-Kerner (monic scaled, 150 sweeps). Returns the degree. */
static int8_t poly_complex_roots(const poly *p, float *re, float *im) {
    int8_t n = p->deg;
    if (n < 1) return 0;
    float a[PDEG + 1];
    float lead = (float)p->c[n].p / (float)p->c[n].q, radius = 1;
    for (int8_t i = 0; i <= n; ++i) a[i] = (float)p->c[i].p / (float)p->c[i].q / lead;
    for (int8_t i = 0; i < n; ++i) radius = fmaxf(radius, 1.0f + fabsf(a[i]));
    for (int8_t i = 0; i < n; ++i) {
        float angle = 6.2831853f * i / n + 0.4f;
        re[i] = radius * 0.5f * cosf(angle);
        im[i] = radius * 0.5f * sinf(angle);
    }
    for (uint8_t iter = 0; iter < 150; ++iter) {
        for (int8_t i = 0; i < n; ++i) {
            float vr = 1, vi = 0, dr = 1, di = 0;
            for (int8_t k = n - 1; k >= 0; --k) {
                float t = vr * re[i] - vi * im[i] + a[k];
                vi = vr * im[i] + vi * re[i];
                vr = t;
            }
            for (int8_t j = 0; j < n; ++j) {
                if (j == i) continue;
                float xr = re[i] - re[j], xi = im[i] - im[j], t = dr * xr - di * xi;
                di = dr * xi + di * xr;
                dr = t;
            }
            float den = dr * dr + di * di;
            if (den == 0) den = 1e-12f;
            re[i] -= (vr * dr + vi * di) / den;
            im[i] -= (vi * dr - vr * di) / den;
        }
    }
    return n;
}

static int32_t round_float(float x) { return (int32_t)(x < 0 ? x - 0.5f : x + 0.5f); }

/* Counts how many times f divides *q exactly and removes it. */
static uint8_t divide_out(poly *q, const poly *f) {
    uint8_t mark = poly_sp, mult = 0;
    poly *quo = poly_new(), *rem = poly_new();
    while (q->deg >= f->deg && !cas_error) {
        poly_divmod(q, f, quo, rem);
        if (rem->deg >= 0) break;
        *q = *quo;
        ++mult;
    }
    poly_sp = mark;
    return mult;
}

/* Integer quadratic factors of q (integer coefficients, no rational roots), found from pairs of numeric
   roots and confirmed by exact division. */
static void split_by_root_pairs(poly *q, poly *f) {
    float re[PDEG], im[PDEG];
    int8_t n = poly_complex_roots(q, re, im);
    int32_t lead = q->c[q->deg].p;
    for (int8_t i = 0; i < n && q->deg >= 4 && !cas_error; ++i) {
        for (int8_t j = i + 1; j < n && q->deg >= 4; ++j) {
            float s = re[i] + re[j], si = im[i] + im[j];
            float pr = re[i] * re[j] - im[i] * im[j], pi = re[i] * im[j] + im[i] * re[j];
            if (fabsf(si) > 1e-3f || fabsf(pi) > 1e-3f * (1.0f + fabsf(pr))) continue;
            for (int32_t a = 1; a <= lead; ++a) {
                if (lead % a) continue;
                int32_t b = round_float(-a * s), c = round_float(a * pr);
                if (fabsf(-a * s - b) > 1e-2f || fabsf(a * pr - c) > 1e-2f * (1.0f + fabsf(a * pr)) || !c) continue;
                f->deg = -1;
                poly_add_term(f, 2, (rat){a, 1});
                poly_add_term(f, 1, (rat){b, 1});
                poly_add_term(f, 0, (rat){c, 1});
                uint8_t m = divide_out(q, f);
                if (m) {
                    add_factor(f, m);
                    break;
                }
            }
        }
    }
}

/* Factors p over the rationals into factor_content * prod(W.factors[i] ^ factor_mult[i]): linear factors from
   rational roots, then quadratic factors from pairs of numeric roots (confirmed exactly), then the rest whole. */
static bool poly_factor(const poly *input) {
    factor_count = 0;
    uint8_t mark = poly_sp;
    poly *q = poly_new(), *f = poly_new();
    *q = *input;
    if (!poly_make_primitive(q, &factor_content)) {
        poly_sp = mark;
        return false;
    }
    rat roots[PDEG];
    uint8_t n = poly_rational_roots(q, roots, PDEG);
    for (uint8_t i = 0; i < n && !cas_error; ++i) {
        f->deg = -1;
        poly_add_term(f, 1, (rat){roots[i].q, 1});
        poly_add_term(f, 0, (rat){-roots[i].p, 1});
        uint8_t m = divide_out(q, f);
        if (m) add_factor(f, m);
    }
    if (q->deg >= 4) split_by_root_pairs(q, f);
    if (q->deg >= 1) {
        rat c;
        poly_make_primitive(q, &c);
        factor_content = rat_mul(factor_content, c);
        /* a leftover that is a power g^m of one irreducible g */
        uint8_t m = 1;
        poly *d = poly_new(), *g = poly_new(), *rem = poly_new();
        poly_deriv(d, q);
        poly_gcd(g, q, d);
        if (g->deg > 0) {
            poly_divmod(q, g, d, rem);
            poly_make_primitive(d, &c);
            *rem = *q;
            uint8_t k = divide_out(rem, d);
            if (rem->deg == 0) {
                *q = *d;
                m = k;
                factor_content = rat_mul(factor_content, rem->c[0]);
            }
        }
        add_factor(q, m);
    } else if (q->deg == 0) {
        factor_content = rat_mul(factor_content, q->c[0]);
    }
    poly_sp = mark;
    return !cas_error;
}

/* Distinct real roots of p, sorted. */
static uint8_t poly_real_roots_numeric(const poly *p, float *out, uint8_t max_roots) {
    float re[PDEG], im[PDEG];
    int8_t n = poly_complex_roots(p, re, im);
    uint8_t count = 0;
    for (int8_t i = 0; i < n; ++i) {
        if (fabsf(im[i]) > 1e-3f * (1.0f + fabsf(re[i]))) continue;
        float x = re[i];
        for (uint8_t k = 0; k < 8; ++k) { /* Newton polish */
            float v = 0, dv = 0;
            for (int8_t j = p->deg; j >= 0; --j) {
                float c = (float)p->c[j].p / (float)p->c[j].q;
                dv = dv * x + v;
                v = v * x + c;
            }
            if (dv == 0) break;
            x -= v / dv;
        }
        bool duplicate = false;
        for (uint8_t j = 0; j < count; ++j)
            if (fabsf(out[j] - x) < 1e-4f * (1.0f + fabsf(x))) duplicate = true;
        if (duplicate || count >= max_roots) continue;
        uint8_t j = count++;
        while (j > 0 && out[j - 1] > x) {
            out[j] = out[j - 1];
            --j;
        }
        out[j] = x;
    }
    return count;
}
