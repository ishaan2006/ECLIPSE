/* cas_calc.inc: simplification, derivatives, antiderivatives, partial fractions and numeric integration.
   Included by stage3_cas.c only. Antiderivatives come from rules (linearity, a table of basic forms with a linear
   inner argument, partial fractions, substitution, integration by parts, trig identities, guess-and-verify by
   differentiation); there are no stored answers. */

static nid isolate_one(nid e, nid v, nid rhs);

/* ---- simplification: the shortest printed form among a few rewrites ---- */

static uint8_t printed_length(nid n) {
    static char measure[200];
    uint8_t len = 0;
    if (!n || !print_node_into(n, measure, &len, sizeof(measure))) return 255;
    return len;
}

static nid together(nid n, nid v) {
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new();
    nid r = 0;
    const char *saved = attempt_begin();
    if (ratfun(n, v, N, D) && D->deg > 0) r = dvd(node_from_poly(N, v), node_from_poly(D, v));
    if (!attempt_end(saved)) r = 0;
    poly_sp = mark;
    return r;
}

/* Trig rewrites. TRIG_SIN_SQ / TRIG_COS_SQ turn even powers of sin (cos) into powers of 1-cos^2 (1-sin^2);
   TRIG_HALF uses sin^2 = (1-cos 2a)/2 and cos^2 = (1+cos 2a)/2; TRIG_TAN uses tan^2 = cos^-2 - 1;
   TRIG_SEC uses cos^-2 = 1 + tan^2 (for the substitution u = tan). */
enum { TRIG_SIN_SQ, TRIG_COS_SQ, TRIG_HALF, TRIG_TAN, TRIG_SEC };

static nid trig_rewrite(nid n, uint8_t mode) {
    if (!n) return 0;
    switch (OP(n)) {
        case OP_ADD: return add(trig_rewrite(A(n), mode), trig_rewrite(B(n), mode));
        case OP_MUL: return mul(trig_rewrite(A(n), mode), trig_rewrite(B(n), mode));
        case OP_POW: {
            nid b = A(n), e = B(n);
            if (OP(b) == OP_FN && is_int(e)) {
                int32_t k = X(e);
                uint8_t f = (uint8_t)Y(b);
                nid a = A(b);
                if (k >= 2 && !(k & 1)) {
                    if (mode == TRIG_SIN_SQ && f == FN_SIN) return pw(sub(N1, pw(fn(FN_COS, a), inum(2))), inum(k / 2));
                    if (mode == TRIG_COS_SQ && f == FN_COS) return pw(sub(N1, pw(fn(FN_SIN, a), inum(2))), inum(k / 2));
                    if (mode == TRIG_HALF && (f == FN_SIN || f == FN_COS)) {
                        nid c = fn(FN_COS, mul(inum(2), a));
                        return pw(mul(NHALF, f == FN_SIN ? sub(N1, c) : add(N1, c)), inum(k / 2));
                    }
                }
                if (mode == TRIG_TAN && f == FN_TAN && k >= 2)
                    return mul(pw(b, inum(k - 2)), sub(pw(fn(FN_COS, a), inum(-2)), N1));
                if (mode == TRIG_SEC && f == FN_COS && k <= -2 && !(k & 1))
                    return pw(add(N1, pw(fn(FN_TAN, a), inum(2))), inum(-k / 2));
            }
            return pw(trig_rewrite(b, mode), trig_rewrite(e, mode));
        }
        case OP_FN: return fn((uint8_t)Y(n), trig_rewrite(A(n), mode));
        default: return n;
    }
}

static nid simplify(nid n) {
    if (!n || cas_error) return n;
    nid best = n, v = XV;
    uint8_t best_len = printed_length(n);
    nid candidates[4];
    candidates[0] = expand(n);
    candidates[1] = together(n, v);
    candidates[2] = expand(trig_rewrite(candidates[0], TRIG_SIN_SQ));
    candidates[3] = candidates[1] ? 0 : together(candidates[0], v);
    for (uint8_t i = 0; i < 4 && !cas_error; ++i) {
        uint8_t len = printed_length(candidates[i]);
        if (candidates[i] && len < best_len) {
            best = candidates[i];
            best_len = len;
        }
    }
    return cas_error ? 0 : best;
}

static nid degrees_to_radians(nid n) {
    if (!n) return 0;
    switch (OP(n)) {
        case OP_ADD: return add(degrees_to_radians(A(n)), degrees_to_radians(B(n)));
        case OP_MUL: return mul(degrees_to_radians(A(n)), degrees_to_radians(B(n)));
        case OP_POW: return pw(degrees_to_radians(A(n)), degrees_to_radians(B(n)));
        case OP_FN:
            if (Y(n) <= FN_TAN && is_num(A(n))) return fn((uint8_t)Y(n), mul(mul(A(n), num(1, 180)), NPI));
            return fn((uint8_t)Y(n), degrees_to_radians(A(n)));
        default: return n;
    }
}

/* ---- derivatives ---- */

static nid diff(nid n, nid v) {
    if (!n || cas_error) return 0;
    if (!depends_on(n, v)) return N0;
    switch (OP(n)) {
        case OP_VAR: return N1;
        case OP_ADD: return add(diff(A(n), v), diff(B(n), v));
        case OP_MUL: return add(mul(diff(A(n), v), B(n)), mul(A(n), diff(B(n), v)));
        case OP_POW: {
            nid b = A(n), e = B(n);
            if (!depends_on(e, v)) return mul(mul(e, pw(b, add(e, NM1))), diff(b, v));
            return mul(n, add(mul(diff(e, v), fn(FN_LN, b)), mul(e, dvd(diff(b, v), b))));
        }
        case OP_FN: {
            nid a = A(n), d, sq = pw(a, inum(2));
            switch (Y(n)) {
                case FN_SIN: d = fn(FN_COS, a); break;
                case FN_COS: d = neg(fn(FN_SIN, a)); break;
                case FN_TAN: d = pw(fn(FN_COS, a), inum(-2)); break;
                case FN_ASIN: d = pw(sub(N1, sq), num(-1, 2)); break;
                case FN_ACOS: d = neg(pw(sub(N1, sq), num(-1, 2))); break;
                case FN_ATAN: d = pw(add(N1, sq), NM1); break;
                case FN_LN:
                    if (OP(a) == OP_FN && Y(a) == FN_ABS) a = A(a);
                    return dvd(diff(a, v), a);
                case FN_ABS: d = dvd(a, n); break;
                case FN_SINH: d = fn(FN_COSH, a); break;
                case FN_COSH: d = fn(FN_SINH, a); break;
                default: d = pw(fn(FN_COSH, a), inum(-2)); break;
            }
            return mul(d, diff(a, v));
        }
        default:
            return NUNDEF;
    }
}

/* ---- numeric helpers ---- */

static float fval(nid n, nid v, float x, bool *ok) {
    fe_bad = false;
    float r = feval(n, v, x);
    *ok = !fe_bad && r == r && r < 1e30f && r > -1e30f;
    return r;
}

/* Numeric check that F' = f at a few points (used to confirm guessed or transformed antiderivatives). */
static bool derivative_matches(nid F, nid f, nid v) {
    static const float points[] = {0.31f, 0.77f, 1.43f, 2.2f};
    uint8_t good = 0;
    nid d = diff(F, v);
    if (!d) return false;
    for (uint8_t i = 0; i < 4; ++i) {
        bool ok1, ok2;
        float a = fval(d, v, points[i], &ok1), b = fval(f, v, points[i], &ok2);
        if (!ok1 || !ok2) continue;
        if (fabsf(a - b) > 1e-3f * (1.0f + fabsf(b))) return false;
        ++good;
    }
    return good >= 2;
}

/* ---- linear systems with rational entries (rows x cols, last column is the right-hand side) ---- */

/* Gauss-Jordan elimination on W.system. Returns the rank of the coefficient part, or -1 if inconsistent. */
static int8_t solve_system(uint8_t rows, uint8_t unknowns) {
    uint8_t rank = 0;
    for (uint8_t col = 0; col < unknowns && rank < rows; ++col) {
        uint8_t pivot = rank;
        while (pivot < rows && W.system[pivot][col].p == 0) ++pivot;
        if (pivot == rows) continue;
        for (uint8_t j = 0; j <= unknowns; ++j) {
            rat t = W.system[pivot][j];
            W.system[pivot][j] = W.system[rank][j];
            W.system[rank][j] = t;
        }
        rat inv = rat_div((rat){1, 1}, W.system[rank][col]);
        for (uint8_t j = 0; j <= unknowns; ++j) W.system[rank][j] = rat_mul(W.system[rank][j], inv);
        for (uint8_t i = 0; i < rows; ++i) {
            if (i == rank || W.system[i][col].p == 0) continue;
            rat f = W.system[i][col];
            for (uint8_t j = 0; j <= unknowns; ++j)
                W.system[i][j] = rat_sub(W.system[i][j], rat_mul(f, W.system[rank][j]));
        }
        ++rank;
    }
    for (uint8_t i = rank; i < rows; ++i)
        if (W.system[i][unknowns].p) return -1;
    return (int8_t)rank;
}

/* ---- partial fractions ---- */

/* After pf_solve: N/D = Q + sum over factors i, powers k = 1..mult of pf_numerator(i, k) / factor_i^k. */
static uint8_t pf_first_unknown[CAS_MAX_FACTORS];
static uint8_t pf_unknowns;

static bool pf_solve(const poly *N, const poly *D, poly *Q) {
    uint8_t mark = poly_sp;
    poly *R = poly_new(), *basis = poly_new(), *fk = poly_new(), *rem = poly_new();
    poly_divmod(N, D, Q, R);
    if (!poly_factor(D)) goto fail;
    uint8_t n = (uint8_t)D->deg, col = 0;
    if (n > CAS_SYS_N) {
        cas_fail("degree too high");
        goto fail;
    }
    memset(W.system, 0, sizeof(W.system));
    for (uint8_t r = 0; r < n; ++r)
        for (uint8_t c = 0; c <= n; ++c) W.system[r][c].q = 1;
    for (uint8_t r = 0; r <= R->deg && r < n; ++r) W.system[r][n] = R->c[r];
    for (uint8_t i = 0; i < factor_count && !cas_error; ++i) {
        pf_first_unknown[i] = col;
        poly_one(fk);
        for (uint8_t k = 1; k <= factor_mult[i]; ++k) {
            poly_mul_into(fk, &W.factors[i]);
            poly_divmod(D, fk, basis, rem);
            for (int8_t j = 0; j < W.factors[i].deg; ++j, ++col) {
                for (int8_t c = 0; c <= basis->deg; ++c)
                    if (c + j < n) W.system[c + j][col] = basis->c[c];
            }
        }
    }
    pf_unknowns = n;
    if (cas_error || col != n || solve_system(n, n) != (int8_t)n) goto fail;
    poly_sp = mark;
    return true;
fail:
    poly_sp = mark;
    return false;
}

static void pf_numerator(uint8_t i, uint8_t k, poly *out) {
    uint8_t d = (uint8_t)W.factors[i].deg, first = (uint8_t)(pf_first_unknown[i] + (k - 1) * d);
    out->deg = -1;
    for (uint8_t j = 0; j < d; ++j) poly_add_term(out, j, W.system[first + j][pf_unknowns]);
}

/* ---- antiderivatives ---- */

static uint8_t int_depth;
static nid integrate(nid n, nid v);

/* u = a*v + b with a constant and nonzero: returns a, else 0. */
static nid linear_coef(nid u, nid v) {
    nid d = diff(u, v);
    return (d && d != N0 && !depends_on(d, v)) ? d : 0;
}

static nid ln_abs(nid u) { return fn(FN_LN, fn(FN_ABS, u)); }
static nid sqrt_of(nid u) { return pw(u, NHALF); }
static nid square(nid u) { return pw(u, inum(2)); }

/* Basic forms f(u) with u linear in v: divide the known antiderivative by u' = a. */
static nid int_table(nid n, nid v) {
    nid a, r;
    if (n == v) return mul(NHALF, square(v));
    if (OP(n) == OP_POW) {
        nid b = A(n), e = B(n);
        if (!depends_on(e, v) && (a = linear_coef(b, v))) {
            if (e == NM1) return dvd(ln_abs(b), a);
            nid e1 = add(e, N1);
            return dvd(pw(b, e1), mul(e1, a));
        }
        if (!depends_on(b, v) && (a = linear_coef(e, v))) return dvd(n, mul(a, fn(FN_LN, b)));
        if (OP(b) == OP_FN && is_int(e) && (a = linear_coef(A(b), v))) {
            nid u = A(b), s = fn(FN_SIN, u), c = fn(FN_COS, u);
            int32_t k = X(e);
            uint8_t f = (uint8_t)Y(b);
            if (f == FN_COS && k == -2) r = fn(FN_TAN, u);
            else if (f == FN_SIN && k == -2) r = neg(dvd(c, s));
            else if (f == FN_COSH && k == -2) r = fn(FN_TANH, u);
            else if (f == FN_COS && k == -1) r = ln_abs(dvd(add(N1, s), c));
            else if (f == FN_SIN && k == -1) r = ln_abs(dvd(sub(N1, c), s));
            else return 0;
            return dvd(r, a);
        }
        return 0;
    }
    if (OP(n) == OP_FN && (a = linear_coef(A(n), v))) {
        nid u = A(n), root = sqrt_of(sub(N1, square(u)));
        switch (Y(n)) {
            case FN_SIN: r = neg(fn(FN_COS, u)); break;
            case FN_COS: r = fn(FN_SIN, u); break;
            case FN_TAN: r = neg(ln_abs(fn(FN_COS, u))); break;
            case FN_LN: r = sub(mul(u, n), u); break;
            case FN_ATAN: r = sub(mul(u, n), mul(NHALF, fn(FN_LN, add(N1, square(u))))); break;
            case FN_ASIN: r = add(mul(u, n), root); break;
            case FN_ACOS: r = sub(mul(u, n), root); break;
            case FN_SINH: r = fn(FN_COSH, u); break;
            case FN_COSH: r = fn(FN_SINH, u); break;
            case FN_TANH: r = fn(FN_LN, fn(FN_COSH, u)); break;
            default: r = mul(NHALF, mul(u, n)); break; /* |u| */
        }
        return dvd(r, a);
    }
    return 0;
}

/* (alpha v^2 + beta v + gamma)^(+-1/2): complete the square s = v + beta/(2 alpha), q = alpha s^2 + delta. */
static nid int_radical(nid n, nid v) {
    if (OP(n) != OP_POW || (B(n) != NHALF && !(is_num(B(n)) && rat_is(rat_val(B(n)), -1, 2)))) return 0;
    uint8_t mark = poly_sp;
    poly *q = poly_new();
    nid r = 0, base = A(n);
    if (!poly_from_node(expand(base), v, q) || q->deg != 2) goto done;
    {
        rat al = q->c[2], be = q->c[1];
        rat de = rat_sub(q->c[0], rat_div(rat_mul(be, be), rat_mul((rat){4, 1}, al)));
        nid s = add(v, num_rat(rat_div(be, rat_mul((rat){2, 1}, al))));
        nid alpha = num_rat(al), delta = num_rat(de), F;
        if (al.p > 0) F = dvd(ln_abs(add(s, sqrt_of(dvd(base, alpha)))), sqrt_of(alpha));
        else if (de.p > 0) F = dvd(fn(FN_ASIN, mul(s, sqrt_of(dvd(neg(alpha), delta)))), sqrt_of(neg(alpha)));
        else goto done;
        if (B(n) == NHALF) F = add(mul(mul(NHALF, s), n), mul(mul(NHALF, delta), F));
        r = F;
        set_method("complete the square");
    }
done:
    poly_sp = mark;
    return r;
}

/* Integral of 1/(w^2 + K) dw. */
static nid int_inverse_square_sum(nid w, nid K) {
    if (K == N0) return neg(pw(w, NM1));
    bool ok;
    float k = fval(K, 0, 0, &ok);
    if (k > 0) {
        nid s = sqrt_of(K);
        return dvd(fn(FN_ATAN, dvd(w, s)), s);
    }
    nid s = sqrt_of(neg(K));
    return dvd(ln_abs(dvd(sub(w, s), add(w, s))), mul(inum(2), s));
}

/* Integral of (B w + C) / f(w)^k for an irreducible quadratic f = a w^2 + b w + c, in terms of the node w. */
static nid int_quadratic_term(rat Bc, rat Cc, const poly *f, uint8_t k, nid w) {
    rat a = f->c[2], b = f->c[1];
    rat disc = rat_sub(rat_mul((rat){4, 1}, rat_mul(a, f->c[0])), rat_mul(b, b)); /* 4ac - b^2 > 0 */
    nid fw = node_from_poly(f, XV), lin = add(mul(num_rat(rat_mul((rat){2, 1}, a)), XV), num_rat(b));
    rat half_b_over_a = rat_div(Bc, rat_mul((rat){2, 1}, a));
    nid r = k == 1 ? mul(num_rat(half_b_over_a), fn(FN_LN, fw))
                   : mul(num_rat(rat_div(half_b_over_a, (rat){1 - k, 1})), pw(fw, inum(1 - k)));
    rat K = rat_sub(Cc, rat_mul(half_b_over_a, b));
    if (K.p) {
        nid sd = sqrt_of(num_rat(disc));
        nid J = mul(dvd(inum(2), sd), fn(FN_ATAN, dvd(lin, sd)));
        for (uint8_t j = 2; j <= k && !cas_error; ++j) {
            rat den = rat_mul((rat){j - 1, 1}, disc);
            J = add(mul(num_rat(rat_div((rat){1, 1}, den)), mul(lin, pw(fw, inum(1 - j)))),
                    mul(num_rat(rat_div(rat_mul((rat){2 * (2 * j - 3), 1}, a), den)), J));
        }
        r = add(r, mul(num_rat(K), J));
    }
    return replace(r, XV, w);
}

/* Integral of g(v)/f(v) for an irreducible even quartic f = L(v^4 + m v^2 + n0), n0 > 0, deg g <= 3. */
static nid int_even_quartic(const poly *g, const poly *f, nid v) {
    if (f->c[3].p || f->c[1].p) return 0;
    rat L = f->c[4], m = rat_div(f->c[2], L), n0 = rat_div(f->c[0], L);
    if (n0.p <= 0) return 0;
    poly wq;
    wq.deg = 2;
    wq.c[2] = (rat){1, 1};
    wq.c[1] = m;
    wq.c[0] = n0;
    /* odd part v (g3 v^2 + g1) dv = 1/2 (g3 w + g1) dw with w = v^2 */
    rat g3 = g->deg >= 3 ? rat_div(g->c[3], L) : (rat){0, 1}, g1 = g->deg >= 1 ? rat_div(g->c[1], L) : (rat){0, 1};
    rat g2 = g->deg >= 2 ? rat_div(g->c[2], L) : (rat){0, 1}, g0 = g->deg >= 0 ? rat_div(g->c[0], L) : (rat){0, 1};
    nid r = N0;
    if (g3.p || g1.p) r = mul(NHALF, int_quadratic_term(g3, g1, &wq, 1, square(v)));
    /* even part: g2 v^2 + g0 = lam (v^2 + c) + mu (v^2 - c), c = sqrt(n0) */
    nid c = sqrt_of(num_rat(n0)), G2 = num_rat(g2), G0c = dvd(num_rat(g0), c), M = num_rat(m);
    nid lam = mul(NHALF, add(G2, G0c)), mu = mul(NHALF, sub(G2, G0c));
    if (lam != N0) r = add(r, mul(lam, int_inverse_square_sum(sub(v, dvd(c, v)), add(M, mul(inum(2), c)))));
    if (mu != N0) r = add(r, mul(mu, int_inverse_square_sum(add(v, dvd(c, v)), sub(M, mul(inum(2), c)))));
    return r;
}

static nid int_rational(const poly *N, const poly *D, nid v) {
    uint8_t mark = poly_sp;
    poly *Q = poly_new(), *g = poly_new();
    nid r = 0;
    if (!pf_solve(N, D, Q)) goto done;
    if (Q->deg >= PDEG) goto done;
    for (int8_t i = Q->deg; i >= 0; --i) Q->c[i + 1] = rat_div(Q->c[i], (rat){i + 1, 1});
    if (Q->deg >= 0) {
        Q->c[0] = (rat){0, 1};
        ++Q->deg;
    }
    r = node_from_poly(Q, v);
    for (uint8_t i = 0; i < factor_count && r; ++i) {
        const poly *f = &W.factors[i];
        nid fv = node_from_poly(f, v);
        for (uint8_t k = 1; k <= factor_mult[i] && r; ++k) {
            pf_numerator(i, k, g);
            if (g->deg < 0) continue;
            nid t;
            if (f->deg == 1) {
                nid A_over_c = num_rat(rat_div(g->c[0], f->c[1]));
                t = k == 1 ? mul(A_over_c, ln_abs(fv)) : mul(mul(A_over_c, num(1, 1 - k)), pw(fv, inum(1 - k)));
            } else if (f->deg == 2) {
                t = int_quadratic_term(g->deg >= 1 ? g->c[1] : (rat){0, 1}, g->c[0], f, k, v);
            } else if (f->deg == 4 && k == 1) {
                t = int_even_quartic(g, f, v);
            } else {
                t = 0;
            }
            r = t ? add(r, t) : 0;
        }
    }
    if (r) set_method(D->deg > 0 ? "partial fractions" : "power rule");
done:
    poly_sp = mark;
    return r;
}

/* Replace powers of base_of(u) whose exponent is an integer multiple of u's exponent by powers of t. */
static nid replace_powers(nid n, nid u, nid t) {
    if (!n) return 0;
    if (n == u) return t;
    switch (OP(n)) {
        case OP_ADD: return add(replace_powers(A(n), u, t), replace_powers(B(n), u, t));
        case OP_MUL: return mul(replace_powers(A(n), u, t), replace_powers(B(n), u, t));
        case OP_POW:
            if (A(n) == base_of(u)) {
                nid k = dvd(B(n), exp_of(u));
                if (k && is_int(k)) return pw(t, k);
            }
            return pw(replace_powers(A(n), u, t), replace_powers(B(n), u, t));
        case OP_FN: return fn((uint8_t)Y(n), replace_powers(A(n), u, t));
        default: return n;
    }
}

static unsigned int candidate_count;
static void collect_candidates(nid n, nid v) {
    if (!depends_on(n, v) || n == v || candidate_count >= 14) return;
    if (OP(n) == OP_FN || OP(n) == OP_POW) {
        list_push(n);
        ++candidate_count;
        if (OP(n) == OP_FN && (Y(n) == FN_SIN || Y(n) == FN_COS)) { /* odd powers: u = the cofunction */
            list_push(fn(Y(n) == FN_SIN ? FN_COS : FN_SIN, A(n)));
            ++candidate_count;
        }
    }
    if (OP(n) == OP_ADD || OP(n) == OP_MUL || OP(n) == OP_POW) {
        collect_candidates(A(n), v);
        collect_candidates(B(n), v);
    } else if (OP(n) == OP_FN) {
        collect_candidates(A(n), v);
    }
}

static nid make_t(void) { return var_node(VAR_PLACEHOLDER); }

/* Express n * dv/du in terms of t = u; 0 if v does not disappear. */
static nid in_terms_of(nid q, nid u, nid v) {
    nid t = make_t(), r = replace_powers(q, u, t);
    if (r && depends_on(r, v) && OP(u) == OP_FN) {
        uint8_t f = (uint8_t)Y(u);
        nid r2 = f == FN_COS ? trig_rewrite(q, TRIG_SIN_SQ) : f == FN_SIN ? trig_rewrite(q, TRIG_COS_SQ)
               : f == FN_TAN ? trig_rewrite(q, TRIG_SEC) : 0;
        if (r2) r = replace_powers(r2, u, t);
    }
    return (r && !depends_on(r, v)) ? r : 0;
}

/* Derivative-divides substitution: for each subexpression u, integrate n/u' in terms of t = u. */
static nid int_substitution(nid n, nid v) {
    unsigned int base = cas_list_sp;
    candidate_count = 0;
    collect_candidates(n, v);
    unsigned int end = cas_list_sp;
    nid r = 0;
    for (unsigned int i = base; i < end && !r && !cas_error; ++i) {
        nid u = W.list[i];
        if (linear_coef(u, v)) continue;
        const char *saved = attempt_begin();
        nid mark = node_mark();
        nid du = diff(u, v);
        nid q = (du && du != N0) ? in_terms_of(dvd(n, du), u, v) : 0;
        nid F = q ? integrate(q, make_t()) : 0;
        if (F) r = replace(F, make_t(), u);
        if (!attempt_end(saved)) r = 0;
        if (!r) node_rollback(mark);
        if (r) {
            char m[40];
            uint8_t len = 0;
            print_node_into(u, m, &len, 28);
            cas_method[0] = '\0';
            snprintf(cas_method, sizeof(cas_method), "u=%s", m);
        }
    }
    cas_list_sp = base;
    return r;
}

/* Rationalizing substitution: u = g(v)^(1/k) with v solved from g(v) = t^k (sqrt(tan x), sqrt(x+1), e^x, ...). */
static nid int_inverse_substitution(nid n, nid v) {
    unsigned int base = cas_list_sp;
    candidate_count = 0;
    collect_candidates(n, v);
    unsigned int end = cas_list_sp;
    nid r = 0, t = make_t();
    for (unsigned int i = base; i < end && !r && !cas_error; ++i) {
        nid u = W.list[i];
        if (OP(u) != OP_POW || !is_num(B(u))) {
            if (!(OP(u) == OP_POW && A(u) == NE)) continue;
        }
        const char *saved = attempt_begin();
        nid g = A(u), tk;
        if (A(u) == NE) {
            g = u;
            tk = t;
        } else {
            g = A(u);
            tk = pw(t, inum(rat_val(B(u)).q));
        }
        nid h = isolate_one(sub(g, tk), v, N0);
        if (h && !depends_on(h, v)) {
            nid q = simplify(mul(replace(n, v, h), diff(h, t)));
            if (q && !depends_on(q, v)) {
                nid F = integrate(q, t);
                if (F) r = replace(F, t, A(u) == NE ? u : pw(g, num(1, rat_val(B(u)).q)));
            }
        }
        if (!attempt_end(saved)) r = 0;
    }
    cas_list_sp = base;
    if (r) set_method("rationalizing substitution");
    return r;
}

static bool is_inverse_kind(nid f) {
    nid b = base_of(f);
    return OP(b) == OP_FN && (Y(b) == FN_LN || (Y(b) >= FN_ASIN && Y(b) <= FN_ATAN)) &&
           (OP(f) != OP_POW || (is_int(B(f)) && X(B(f)) > 0));
}

static bool is_polynomial_factor(nid f, nid v) {
    uint8_t mark = poly_sp;
    poly *p = poly_new();
    bool ok = poly_from_node(expand(f), v, p) && p->deg >= 1;
    poly_sp = mark;
    return ok;
}

/* Integration by parts: u = an inverse-type factor (ln, atan, ...) or else a polynomial factor. */
static nid int_parts(nid n, nid v) {
    nid u = 0;
    if (is_inverse_kind(n)) u = n;
    for (nid it = n; !u && OP(n) == OP_MUL;) {
        nid f = OP(it) == OP_MUL ? A(it) : it;
        if (is_inverse_kind(f)) u = f;
        if (OP(it) != OP_MUL) break;
        it = B(it);
    }
    for (nid it = n; !u && OP(n) == OP_MUL;) {
        nid f = OP(it) == OP_MUL ? A(it) : it;
        if (depends_on(f, v) && is_polynomial_factor(f, v)) u = f;
        if (OP(it) != OP_MUL) break;
        it = B(it);
    }
    if (!u) return 0;
    nid dv = dvd(n, u), V = integrate(dv, v);
    if (!V) return 0;
    nid rest = integrate(expand(mul(diff(u, v), V)), v);
    if (!rest) return 0;
    char m[40];
    uint8_t len = 0;
    print_node_into(u, m, &len, 28);
    cas_method[0] = '\0';
    snprintf(cas_method, sizeof(cas_method), "parts u=%s", m);
    return sub(mul(u, V), rest);
}

/* e^p * sin(q) or e^p * cos(q) with p, q linear. */
static nid int_exp_trig(nid n, nid v) {
    if (OP(n) != OP_MUL || OP(B(n)) == OP_MUL) return 0;
    nid e = A(n), t = B(n);
    if (OP(e) == OP_FN) {
        nid s = e;
        e = t;
        t = s;
    }
    if (OP(e) != OP_POW || A(e) != NE || OP(t) != OP_FN || (Y(t) != FN_SIN && Y(t) != FN_COS)) return 0;
    nid al = linear_coef(B(e), v), be = linear_coef(A(t), v);
    if (!al || !be) return 0;
    nid s = fn(FN_SIN, A(t)), c = fn(FN_COS, A(t));
    nid inner = Y(t) == FN_SIN ? sub(mul(al, s), mul(be, c)) : add(mul(al, c), mul(be, s));
    set_method("parts twice");
    return dvd(mul(e, inner), add(square(al), square(be)));
}

/* sin(A)*cos(B) style products with different arguments -> sums. */
static nid int_product_to_sum(nid n, nid v) {
    if (OP(n) != OP_MUL || OP(B(n)) == OP_MUL) return 0;
    nid f = A(n), g = B(n);
    if (OP(f) != OP_FN || OP(g) != OP_FN || Y(f) > FN_COS || Y(g) > FN_COS || A(f) == A(g)) return 0;
    if (Y(f) == FN_COS && Y(g) == FN_SIN) {
        nid s = f;
        f = g;
        g = s;
    }
    nid p = add(A(f), A(g)), m = sub(A(f), A(g)), r;
    if (Y(f) == FN_SIN && Y(g) == FN_SIN) r = sub(fn(FN_COS, m), fn(FN_COS, p));
    else if (Y(f) == FN_COS) r = add(fn(FN_COS, m), fn(FN_COS, p));
    else r = add(fn(FN_SIN, p), fn(FN_SIN, m));
    set_method("product to sum");
    return integrate(mul(NHALF, r), v);
}

/* sec^k reduction: int cos(u)^-k = sin/((k-1) a cos^(k-1)) + (k-2)/(k-1) int cos^-(k-2). */
static nid int_sec_power(nid n, nid v) {
    if (OP(n) != OP_POW || OP(A(n)) != OP_FN || Y(A(n)) != FN_COS || !is_int(B(n)) || X(B(n)) > -3) return 0;
    nid a = linear_coef(A(A(n)), v);
    if (!a) return 0;
    int32_t k = -X(B(n));
    nid c = A(n), rest = integrate(pw(c, inum(2 - k)), v);
    if (!rest) return 0;
    set_method("reduction formula");
    return add(dvd(fn(FN_SIN, A(c)), mul(mul(inum(k - 1), a), pw(c, inum(k - 1)))), mul(num(k - 2, k - 1), rest));
}

/* Rational functions of sin and cos of one linear argument that are homogeneous: t = tan(arg). */
static nid trig_argument;
static bool find_trig_argument(nid n, nid v) {
    if (OP(n) == OP_FN && Y(n) <= FN_TAN && depends_on(n, v)) {
        if (!trig_argument) trig_argument = A(n);
        return A(n) == trig_argument;
    }
    if (OP(n) == OP_ADD || OP(n) == OP_MUL || OP(n) == OP_POW)
        return find_trig_argument(A(n), v) && find_trig_argument(B(n), v);
    return OP(n) != OP_FN;
}

static nid int_tan_substitution(nid n, nid v) {
    trig_argument = 0;
    if (!find_trig_argument(n, v) || !trig_argument) return 0;
    nid a = linear_coef(trig_argument, v);
    if (!a) return 0;
    nid t = make_t(), s = fn(FN_SIN, trig_argument), c = fn(FN_COS, trig_argument);
    nid q = replace(replace(replace(n, s, t), c, N1), fn(FN_TAN, trig_argument), t);
    if (!q || depends_on(q, v)) return 0;
    nid F = integrate(dvd(q, mul(a, add(N1, square(t)))), t);
    if (!F) return 0;
    F = replace(F, t, fn(FN_TAN, trig_argument));
    if (!derivative_matches(F, n, v)) return 0;
    set_method("t=tan");
    return F;
}

static nid int_trig_powers(nid n, nid v) {
    nid r = trig_rewrite(n, TRIG_TAN);
    if (r == n) r = trig_rewrite(n, TRIG_HALF);
    if (!r || r == n) return 0;
    set_method("trig identity");
    return integrate(expand(r), v);
}

/* Guess F among {t, v*t} for each term t of n and keep it if F' = n exactly. */
static nid int_guess(nid n, nid v) {
    nid e = expand(n);
    for (nid it = e; it;) {
        nid t = OP(it) == OP_ADD ? A(it) : it;
        for (uint8_t k = 0; k < 2; ++k) {
            nid F = k ? mul(v, t) : t;
            if (expand(sub(diff(F, v), e)) == N0) {
                set_method("guess and check");
                return F;
            }
        }
        it = OP(it) == OP_ADD ? B(it) : 0;
    }
    return 0;
}

typedef nid (*int_strategy)(nid, nid);
static const int_strategy int_strategies[] = {
    int_table, int_radical, int_exp_trig, int_product_to_sum, int_sec_power, int_substitution,
    int_parts, int_trig_powers, int_tan_substitution, int_guess, int_inverse_substitution,
};

static nid integrate(nid n, nid v) {
    if (!n || cas_error) return 0;
    if (!depends_on(n, v)) return mul(n, v);
    if (OP(n) == OP_ADD) {
        nid r = N0;
        for (nid it = n; it && r;) {
            nid t = OP(it) == OP_ADD ? A(it) : it;
            nid f = integrate(t, v);
            r = f ? add(r, f) : 0;
            it = OP(it) == OP_ADD ? B(it) : 0;
        }
        if (r) return r;
    }
    if (OP(n) == OP_MUL) {
        nid c = N1, rest = N1;
        for (nid it = n;;) {
            nid f = OP(it) == OP_MUL ? A(it) : it;
            if (depends_on(f, v)) rest = mul(rest, f);
            else c = mul(c, f);
            if (OP(it) != OP_MUL) break;
            it = B(it);
        }
        if (c != N1) {
            nid f = integrate(rest, v);
            return f ? mul(c, f) : 0;
        }
    }
    if (++int_depth > 12) {
        --int_depth;
        return 0;
    }
    nid r = 0;
    uint8_t mark = poly_sp;
    poly *N = poly_new(), *D = poly_new();
    const char *saved = attempt_begin();
    bool rational = ratfun(n, v, N, D);
    if (!attempt_end(saved)) rational = false;
    if (rational) r = int_rational(N, D, v);
    poly_sp = mark;
    if (!r) {
        for (uint8_t i = 0; i < sizeof(int_strategies) / sizeof(int_strategies[0]) && !r && !cas_error; ++i) {
            saved = attempt_begin();
            nid nodes = node_mark();
            r = int_strategies[i](n, v);
            if (!attempt_end(saved) || (r && (contains_bad(r) || (i >= 5 && !derivative_matches(r, n, v))))) r = 0;
            if (!r) node_rollback(nodes);
        }
        if (!r && !cas_error) {
            nid e = expand(n);
            if (e != n && e) r = integrate(e, v);
        }
    }
    --int_depth;
    return r;
}
