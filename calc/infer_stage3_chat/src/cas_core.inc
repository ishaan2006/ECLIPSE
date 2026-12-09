/* cas_core.inc: exact rationals, hash-consed expression nodes and the canonical simplifying constructors.
   Included by stage3_cas.c only.

   Canonical form (every node is built through add/mul/pw/fn, so equal expressions get the same node id):
   - subtraction is a + (-1)*b, division is a * b^-1, sqrt(a) is a^(1/2), e^a is pow(E, a)
   - ADD is a right-nested chain of terms, like terms combined, sorted by term order, constants last
   - MUL is a right-nested chain: optional numeric coefficient first, then factors sorted, equal bases combined
   - a number times a sum is distributed (2(x+1) = 2x+2), other products of sums are left alone */

typedef unsigned int nid;
typedef struct { int32_t p, q; } rat;

enum { OP_NUM = 1, OP_VAR, OP_CONST, OP_ADD, OP_MUL, OP_POW, OP_FN, OP_UNDEF, OP_INF };
enum { FN_SIN = 1, FN_COS, FN_TAN, FN_ASIN, FN_ACOS, FN_ATAN, FN_LN, FN_ABS, FN_SINH, FN_COSH, FN_TANH };
#define CONST_PI 'p'
#define CONST_E 'e'
#define VAR_PLACEHOLDER '#'
#define VAR_DERIVATIVE_STEP 256 /* y' is var code 'y' + 256, y'' is 'y' + 512 */

#define CAS_NODE_CAP 540
#define CAS_HASH 128
#define CAS_LIST_CAP 220
#define PDEG 12
#define POLY_POOL 18
#define CAS_MAX_FACTORS 8
#define CAS_SYS_N 12

struct cas_node { int32_t x, y; nid next; uint8_t op; };
typedef struct { int8_t deg; rat c[PDEG + 1]; } poly;

struct cas_workspace {
    struct cas_node nodes[CAS_NODE_CAP];
    nid hash_heads[CAS_HASH];
    nid list[CAS_LIST_CAP];
    poly polys[POLY_POOL];
    poly factors[CAS_MAX_FACTORS];
    rat system[CAS_SYS_N][CAS_SYS_N + 1];
};
static struct cas_workspace W;

static nid cas_node_count;
static unsigned int cas_list_sp;
static uint8_t poly_sp;
static const char *cas_error;

#define OP(n) (W.nodes[n].op)
#define X(n) (W.nodes[n].x)
#define Y(n) (W.nodes[n].y)
#define A(n) ((nid)W.nodes[n].x)
#define B(n) ((nid)W.nodes[n].y)

/* Fixed ids, created in this order by cas_reset(). */
#define N0 1
#define N1 2
#define NM1 3
#define NHALF 4
#define NPI 5
#define NE 6
#define NUNDEF 7

static nid cas_fail(const char *message) {
    if (!cas_error) cas_error = message;
    return 0;
}

static nid intern(uint8_t op, int32_t x, int32_t y) {
    if (cas_error) return 0;
    uint32_t h = (uint32_t)op * 2654435761u ^ (uint32_t)x * 40503u ^ (uint32_t)y * 9973u;
    uint8_t bucket = (uint8_t)((h ^ (h >> 9) ^ (h >> 17)) & (CAS_HASH - 1));
    for (nid i = W.hash_heads[bucket]; i; i = W.nodes[i].next)
        if (W.nodes[i].op == op && W.nodes[i].x == x && W.nodes[i].y == y) return i;
    if (cas_node_count >= CAS_NODE_CAP) return cas_fail("too complex");
    nid id = cas_node_count++;
    W.nodes[id].x = x;
    W.nodes[id].y = y;
    W.nodes[id].op = op;
    W.nodes[id].next = W.hash_heads[bucket];
    W.hash_heads[bucket] = id;
    return id;
}

/* Nodes made by a failed attempt are garbage: drop everything created after mark. Safe because older nodes never
   point to newer ones and each hash chain is ordered newest first. */
static nid node_mark(void) { return cas_node_count; }
static void node_rollback(nid mark) {
    if (mark >= cas_node_count) return;
    for (uint8_t b = 0; b < CAS_HASH; ++b)
        while (W.hash_heads[b] >= mark) W.hash_heads[b] = W.nodes[W.hash_heads[b]].next;
    cas_node_count = mark;
}

static void cas_reset(void) {
    memset(W.hash_heads, 0, sizeof(W.hash_heads));
    cas_node_count = 1;
    cas_list_sp = 0;
    poly_sp = 0;
    cas_error = 0;
    intern(OP_NUM, 0, 1);
    intern(OP_NUM, 1, 1);
    intern(OP_NUM, -1, 1);
    intern(OP_NUM, 1, 2);
    intern(OP_CONST, CONST_PI, 0);
    intern(OP_CONST, CONST_E, 0);
    intern(OP_UNDEF, 0, 0);
}

/* ---- exact rationals (int32 numerator and denominator, int64 intermediates) ---- */

static int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static bool rat_set(int64_t p, int64_t q, rat *out) {
    if (q == 0) return false;
    if (q < 0) {
        p = -p;
        q = -q;
    }
    int64_t g = gcd64(p, q);
    if (g > 1) {
        p /= g;
        q /= g;
    }
    if (p > 0x7fffffffLL || p < -0x7fffffffLL || q > 0x7fffffffLL) return false;
    out->p = (int32_t)p;
    out->q = (int32_t)q;
    return true;
}

static rat rat_mk(int64_t p, int64_t q) {
    rat r = {0, 1};
    if (!rat_set(p, q, &r)) cas_fail(q ? "number too large" : "division by zero");
    return r;
}

static rat rat_add(rat a, rat b) { return rat_mk((int64_t)a.p * b.q + (int64_t)b.p * a.q, (int64_t)a.q * b.q); }
static rat rat_sub(rat a, rat b) { return rat_mk((int64_t)a.p * b.q - (int64_t)b.p * a.q, (int64_t)a.q * b.q); }
static rat rat_mul(rat a, rat b) { return rat_mk((int64_t)a.p * b.p, (int64_t)a.q * b.q); }
static rat rat_div(rat a, rat b) { return rat_mk((int64_t)a.p * b.q, (int64_t)a.q * b.p); }
static bool rat_is(rat a, int32_t p, int32_t q) { return a.p == p && a.q == q; }

/* ---- leaves ---- */

static nid num(int64_t p, int64_t q) {
    rat r;
    if (!rat_set(p, q, &r)) return cas_fail(q ? "number too large" : "division by zero");
    return intern(OP_NUM, r.p, r.q);
}
static nid num_rat(rat r) { return cas_error ? 0 : intern(OP_NUM, r.p, r.q); }
static rat rat_val(nid n) { rat r = {X(n), Y(n)}; return r; }
static bool is_num(nid n) { return OP(n) == OP_NUM; }
static bool is_int(nid n) { return OP(n) == OP_NUM && Y(n) == 1; }
static nid var_node(int32_t code) { return intern(OP_VAR, code, 0); }
static nid inf_node(int32_t sign) { return intern(OP_INF, sign, 0); }

static bool depends_on(nid n, nid v) {
    for (;;) {
        if (n == v) return true;
        switch (OP(n)) {
            case OP_ADD: case OP_MUL: case OP_POW:
                if (depends_on(A(n), v)) return true;
                n = B(n);
                continue;
            case OP_FN:
                n = A(n);
                continue;
            default:
                return false;
        }
    }
}

static bool contains_bad(nid n) {
    switch (OP(n)) {
        case OP_UNDEF: case OP_INF: return true;
        case OP_ADD: case OP_MUL: case OP_POW: return contains_bad(A(n)) || contains_bad(B(n));
        case OP_FN: return contains_bad(A(n));
        default: return false;
    }
}

/* ---- total order used to sort terms and factors ---- */

static uint8_t order_rank(nid n) {
    switch (OP(n)) {
        case OP_NUM: return 0;
        case OP_CONST: return X(n) == CONST_PI ? 1 : 3;
        case OP_VAR: return 2;
        case OP_POW: return 4;
        case OP_MUL: return 5;
        case OP_ADD: return 6;
        case OP_FN: return 7;
        default: return 8;
    }
}

static int8_t node_cmp(nid a, nid b) {
    while (a != b) {
        uint8_t ra = order_rank(a), rb = order_rank(b);
        if (ra != rb) return ra < rb ? -1 : 1;
        switch (OP(a)) {
            case OP_NUM: { /* smaller magnitude first, negative first on ties: (x-1)(x+1)(x-5) */
                int64_t l = (int64_t)X(a) * Y(b), r = (int64_t)X(b) * Y(a);
                int64_t al = l < 0 ? -l : l, ar = r < 0 ? -r : r;
                if (al != ar) return al < ar ? -1 : 1;
                return l < r ? -1 : 1;
            }
            case OP_FN:
                if (Y(a) != Y(b)) return Y(a) < Y(b) ? -1 : 1;
                a = A(a);
                b = A(b);
                continue;
            case OP_ADD: case OP_MUL: case OP_POW: {
                int8_t c = node_cmp(A(a), A(b));
                if (c) return c;
                a = B(a);
                b = B(b);
                continue;
            }
            default:
                return X(a) < X(b) ? -1 : 1;
        }
    }
    return 0;
}

static nid base_of(nid f) { return OP(f) == OP_POW ? A(f) : f; }
static nid exp_of(nid f) { return OP(f) == OP_POW ? B(f) : N1; }

static int8_t factor_cmp(nid a, nid b) {
    int8_t c = node_cmp(base_of(a), base_of(b));
    return c ? c : node_cmp(exp_of(a), exp_of(b));
}

static int32_t term_degree(nid t) {
    if (OP(t) == OP_VAR) return 1;
    if (OP(t) == OP_POW && OP(A(t)) == OP_VAR && is_int(B(t))) return X(B(t));
    if (OP(t) == OP_MUL) return term_degree(A(t)) + term_degree(B(t));
    return 0;
}

/* Term order inside a sum, comparing the non-numeric parts: higher degree first, pure numbers last. */
static int8_t term_cmp(nid ra, nid rb) {
    if (ra == rb) return 0;
    if (ra == N1) return 1;
    if (rb == N1) return -1;
    int32_t da = term_degree(ra), db = term_degree(rb);
    if (da != db) return da > db ? -1 : 1;
    return node_cmp(ra, rb);
}

static bool list_push(nid n) {
    if (cas_list_sp >= CAS_LIST_CAP) {
        cas_fail("too complex");
        return false;
    }
    W.list[cas_list_sp++] = n;
    return true;
}

/* ---- simplifying constructors ---- */

static nid add(nid a, nid b);
static nid mul(nid a, nid b);
static nid pw(nid b, nid e);
static nid fn(uint8_t f, nid a);

static nid neg(nid a) { return mul(NM1, a); }
static nid sub(nid a, nid b) { return add(a, neg(b)); }
static nid dvd(nid a, nid b) { return mul(a, pw(b, NM1)); }
static nid inum(int32_t v) { return num(v, 1); }

static nid term_coef(nid t) {
    if (OP(t) == OP_NUM) return t;
    if (OP(t) == OP_MUL && OP(A(t)) == OP_NUM) return A(t);
    return N1;
}
static nid term_rest(nid t) {
    if (OP(t) == OP_NUM) return N1;
    if (OP(t) == OP_MUL && OP(A(t)) == OP_NUM) return B(t);
    return t;
}
static nid with_coef(nid c, nid rest) {
    if (c == N0) return N0;
    if (rest == N1) return c;
    if (c == N1) return rest;
    return intern(OP_MUL, c, rest);
}

static bool push_chain(nid n, uint8_t op) {
    while (OP(n) == op) {
        if (!list_push(A(n))) return false;
        n = B(n);
    }
    return list_push(n);
}

static nid add(nid a, nid b) {
    if (!a || !b) return 0;
    if (a == NUNDEF || b == NUNDEF) return NUNDEF;
    if (a == N0) return b;
    if (b == N0) return a;
    if (OP(a) == OP_NUM && OP(b) == OP_NUM) return num_rat(rat_add(rat_val(a), rat_val(b)));
    unsigned int base = cas_list_sp;
    nid result = 0;
    if (!push_chain(a, OP_ADD) || !push_chain(b, OP_ADD)) goto done;
    unsigned int count = cas_list_sp - base;
    for (unsigned int i = 0; i < count; ++i)
        if (!list_push(term_coef(W.list[base + i]))) goto done;
    nid *rest = &W.list[base], *coef = &W.list[base + count];
    for (unsigned int i = 0; i < count; ++i) rest[i] = term_rest(rest[i]);
    for (unsigned int i = 0; i < count; ++i) {
        if (coef[i] == N0) continue;
        for (unsigned int j = i + 1; j < count; ++j) {
            if (coef[j] != N0 && rest[j] == rest[i]) {
                coef[i] = num_rat(rat_add(rat_val(coef[i]), rat_val(coef[j])));
                coef[j] = N0;
                if (!coef[i]) goto done;
            }
        }
    }
    unsigned int kept = 0;
    for (unsigned int i = 0; i < count; ++i) {
        if (coef[i] == N0) continue;
        nid r = rest[i], c = coef[i];
        unsigned int j = kept++;
        while (j > 0 && term_cmp(rest[j - 1], r) > 0) {
            rest[j] = rest[j - 1];
            coef[j] = coef[j - 1];
            --j;
        }
        rest[j] = r;
        coef[j] = c;
    }
    if (!kept) {
        result = N0;
        goto done;
    }
    result = with_coef(coef[kept - 1], rest[kept - 1]);
    for (unsigned int i = kept - 1; i-- > 0;) result = intern(OP_ADD, with_coef(coef[i], rest[i]), result);
done:
    cas_list_sp = base;
    return cas_error ? 0 : result;
}

static nid num_pow(nid b, nid e);

static nid mul(nid a, nid b) {
    if (!a || !b) return 0;
    if (a == NUNDEF || b == NUNDEF) return NUNDEF;
    if (a == N0 || b == N0) return N0;
    if (a == N1) return b;
    if (b == N1) return a;
    if (OP(a) == OP_NUM && OP(b) == OP_NUM) return num_rat(rat_mul(rat_val(a), rat_val(b)));
    if (OP(a) == OP_NUM && OP(b) == OP_ADD) return add(mul(a, A(b)), mul(a, B(b)));
    if (OP(b) == OP_NUM && OP(a) == OP_ADD) return add(mul(b, A(a)), mul(b, B(a)));
    unsigned int base = cas_list_sp;
    nid result = 0;
    rat coef = {1, 1};
    bool regroup = false;
    if (!push_chain(a, OP_MUL) || !push_chain(b, OP_MUL)) goto done;
    unsigned int count = 0;
    for (unsigned int i = base; i < cas_list_sp; ++i) {
        nid f = W.list[i];
        if (OP(f) == OP_NUM) coef = rat_mul(coef, rat_val(f));
        else W.list[base + count++] = f;
    }
    cas_list_sp = base + count;
    for (unsigned int i = 0; i < count; ++i)
        if (!list_push(exp_of(W.list[base + i]))) goto done;
    nid *bs = &W.list[base], *ex = &W.list[base + count];
    for (unsigned int i = 0; i < count; ++i) bs[i] = base_of(bs[i]);
    for (unsigned int i = 0; i < count; ++i) {
        if (!ex[i]) continue;
        for (unsigned int j = i + 1; j < count; ++j) {
            if (ex[j] && bs[j] == bs[i]) {
                ex[i] = add(ex[i], ex[j]);
                ex[j] = 0;
                if (!ex[i]) goto done;
            }
        }
    }
    unsigned int kept = 0;
    for (unsigned int i = 0; i < count; ++i) {
        if (!ex[i]) continue;
        nid f = pw(bs[i], ex[i]);
        if (!f) goto done;
        if (f == NUNDEF) {
            result = NUNDEF;
            goto done;
        }
        if (f == N1) continue;
        if (OP(f) == OP_NUM) {
            coef = rat_mul(coef, rat_val(f));
            continue;
        }
        if (OP(f) == OP_MUL) regroup = true;
        unsigned int j = kept++;
        while (j > 0 && factor_cmp(bs[j - 1], f) > 0) {
            bs[j] = bs[j - 1];
            --j;
        }
        bs[j] = f;
    }
    if (cas_error) goto done;
    if (coef.p == 0) {
        result = N0;
        goto done;
    }
    if (regroup) {
        /* A power produced a product (for example 8^(1/2) = 2*2^(1/2)): multiply the pieces again. */
        result = num_rat(coef);
        for (unsigned int i = 0; i < kept && result; ++i) result = mul(result, bs[i]);
        goto done;
    }
    if (!kept) {
        result = num_rat(coef);
        goto done;
    }
    if (kept == 1 && OP(bs[0]) == OP_ADD && !rat_is(coef, 1, 1)) {
        result = mul(num_rat(coef), bs[0]);
        goto done;
    }
    result = bs[kept - 1];
    for (unsigned int i = kept - 1; i-- > 0;) result = intern(OP_MUL, bs[i], result);
    if (!rat_is(coef, 1, 1)) result = intern(OP_MUL, num_rat(coef), result);
done:
    cas_list_sp = base;
    return cas_error ? 0 : result;
}

/* Exact power of a rational. Fractional exponents keep the smallest radical: 8^(1/2) = 2*2^(1/2),
   (1/2)^(1/2) = 2^(1/2)/2. Even roots of negative numbers stay unevaluated. */
static nid num_pow(nid b, nid e) {
    rat base = rat_val(b), ex = rat_val(e);
    if (ex.q == 1) {
        int32_t k = ex.p;
        if (k > 62 || k < -62) return cas_fail("number too large");
        if (k < 0) {
            if (!base.p) return NUNDEF;
            base = rat_div((rat){1, 1}, base);
            k = -k;
        }
        rat r = {1, 1};
        while (k-- > 0 && !cas_error) r = rat_mul(r, base);
        return num_rat(r);
    }
    bool negative = base.p < 0;
    if (negative) {
        if (ex.q % 2 == 0) return intern(OP_POW, b, e);
        base.p = -base.p;
    }
    int32_t n = ex.q, m = ex.p;
    int32_t k = m / n;
    if (m % n < 0) --k;
    int32_t r = m - k * n;
    if (n > 4) return intern(OP_POW, b, e);
    int64_t radicand = 1;
    for (int32_t i = 0; i < r; ++i) radicand *= base.p;
    for (int32_t i = 0; i < n - r; ++i) radicand *= base.q;
    if (radicand > 0x7fffffffLL) return intern(OP_POW, b, e);
    int32_t left = (int32_t)radicand, outside = 1;
    for (int32_t d = 2;; ++d) {
        int32_t dn = d * d;
        if (n == 3) dn *= d;
        if (n == 4) dn *= d * d;
        if (dn > left || dn <= 0) break;
        while (left % dn == 0) {
            left /= dn;
            outside *= d;
        }
    }
    nid whole = num_pow(num_rat(base), inum(k));
    nid radical = left == 1 ? N1 : intern(OP_POW, inum(left), num(1, n));
    nid result = mul(mul(whole, num(outside, base.q)), radical);
    if (negative && (m & 1)) result = neg(result);
    return result;
}

static nid pw(nid b, nid e) {
    if (!b || !e) return 0;
    if (b == NUNDEF || e == NUNDEF) return NUNDEF;
    if (e == N0) return b == N0 ? NUNDEF : N1;
    if (e == N1) return b;
    if (b == N1) return N1;
    if (b == N0) {
        if (OP(e) == OP_NUM) return X(e) > 0 ? N0 : NUNDEF;
        return intern(OP_POW, b, e);
    }
    if (OP(b) == OP_NUM && OP(e) == OP_NUM) return num_pow(b, e);
    /* (b^k)^e = b^(ke) for integer e, and always for e^a and for the substitution variable (taken as positive). */
    if (OP(b) == OP_POW && (is_int(e) || A(b) == NE || A(b) == var_node(VAR_PLACEHOLDER))) return pw(A(b), mul(B(b), e));
    if (OP(b) == OP_MUL && is_int(e)) return mul(pw(A(b), e), pw(B(b), e));
    if (b == NE) {
        if (OP(e) == OP_FN && Y(e) == FN_LN) return A(e);
        if (OP(e) == OP_MUL && OP(A(e)) == OP_NUM && OP(B(e)) == OP_FN && Y(B(e)) == FN_LN)
            return pw(A(B(e)), A(e));
    }
    return intern(OP_POW, b, e);
}

static bool negative_leading(nid a) {
    if (OP(a) == OP_NUM) return X(a) < 0;
    if (OP(a) == OP_MUL && OP(A(a)) == OP_NUM) return X(A(a)) < 0;
    return false;
}

static bool pi_ratio(nid a, rat *r) {
    if (a == N0) { r->p = 0; r->q = 1; return true; }
    if (a == NPI) { r->p = 1; r->q = 1; return true; }
    if (OP(a) == OP_MUL && OP(A(a)) == OP_NUM && B(a) == NPI) {
        *r = rat_val(A(a));
        return true;
    }
    return false;
}

/* sin(r*pi) for the angles with a closed form (multiples of pi/6 and pi/4); 0 when there is none.
   The angle is reduced to [0, pi/2] by periodicity and symmetry first. */
static nid sin_of_pi_multiple(rat r) {
    int64_t q = r.q, p = r.p % (2 * q);
    if (p < 0) p += 2 * q;
    bool negative = false;
    if (p >= q) {
        negative = true;
        p -= q;
    }
    if (2 * p > q) p = q - p;
    rat a;
    if (!rat_set(p, q, &a)) return 0;
    nid v;
    if (a.p == 0) v = N0;
    else if (rat_is(a, 1, 2)) v = N1;
    else if (rat_is(a, 1, 6)) v = NHALF;
    else if (rat_is(a, 1, 4)) v = mul(NHALF, pw(inum(2), NHALF));
    else if (rat_is(a, 1, 3)) v = mul(NHALF, pw(inum(3), NHALF));
    else return 0;
    return negative ? neg(v) : v;
}

static nid fn(uint8_t f, nid a) {
    if (!a) return 0;
    if (a == NUNDEF) return NUNDEF;
    rat r;
    /* f(f^-1(z)) = z; atan(tan z) = z as well (the principal branch, enough for antiderivatives). */
    if (OP(a) == OP_FN && ((f <= FN_TAN && Y(a) == f + FN_ASIN - FN_SIN) || (f == FN_ATAN && Y(a) == FN_TAN)))
        return A(a);
    if (f <= FN_TAN) {
        if (pi_ratio(a, &r)) {
            nid s = sin_of_pi_multiple(f == FN_COS ? rat_add(r, (rat){1, 2}) : r);
            if (s && f == FN_TAN) {
                nid c = sin_of_pi_multiple(rat_add(r, (rat){1, 2}));
                if (c == N0) return NUNDEF;
                s = c ? dvd(s, c) : 0;
            }
            if (s) return s;
        }
        if (negative_leading(a)) {
            nid v = fn(f, neg(a));
            return f == FN_COS ? v : neg(v);
        }
    } else if (f <= FN_ATAN) {
        if (negative_leading(a)) {
            nid v = fn(f, neg(a));
            return f == FN_ACOS ? sub(NPI, v) : neg(v);
        }
        /* Inverse of the closed-form angles k*pi/12 in [0, pi/2], found by computing each forward value. */
        uint8_t forward = (uint8_t)(f - FN_ASIN + FN_SIN);
        for (int32_t k = 0; k <= (f == FN_ATAN ? 5 : 6); ++k) {
            nid angle = mul(num(k, 12), NPI);
            if (fn(forward, angle) == a) return angle;
        }
    } else if (f == FN_LN) {
        if (a == N1) return N0;
        if (a == NE) return N1;
        if (OP(a) == OP_POW && A(a) == NE) return B(a);
        if (OP(a) == OP_FN && Y(a) == FN_ABS && OP(A(a)) == OP_POW && is_int(B(A(a)))) /* ln|b^k| = k ln|b| */
            return mul(B(A(a)), fn(FN_LN, fn(FN_ABS, A(A(a)))));
        if (OP(a) == OP_NUM && X(a) <= 0) return NUNDEF;
        if (OP(a) == OP_NUM && Y(a) != 1) return sub(fn(FN_LN, inum(X(a))), fn(FN_LN, inum(Y(a))));
        if (OP(a) == OP_NUM) { /* ln(b^k) = k ln(b) for the smallest base b */
            for (int32_t b = 2; (int64_t)b * b <= X(a); ++b) {
                int32_t k = 0;
                int64_t m = 1;
                while (m < X(a)) {
                    m *= b;
                    ++k;
                }
                if (m == X(a)) return mul(inum(k), fn(FN_LN, inum(b)));
            }
        }
    } else if (f == FN_ABS) {
        if (OP(a) == OP_NUM) return X(a) < 0 ? neg(a) : a;
        if (OP(a) == OP_CONST) return a;
        if (negative_leading(a)) return fn(f, neg(a));
        if (OP(a) == OP_POW && (A(a) == NE || (is_int(B(a)) && !(X(B(a)) & 1)))) return a;
        if (OP(a) == OP_FN && Y(a) == FN_ABS) return a;
    } else {
        if (a == N0) return f == FN_COSH ? N1 : N0;
        if (negative_leading(a)) {
            nid v = fn(f, neg(a));
            return f == FN_COSH ? v : neg(v);
        }
    }
    return intern(OP_FN, a, f);
}

/* Rebuild n with every occurrence of target replaced (target may be any subexpression). */
static nid replace(nid n, nid target, nid with) {
    if (!n) return 0;
    if (n == target) return with;
    switch (OP(n)) {
        case OP_ADD: return add(replace(A(n), target, with), replace(B(n), target, with));
        case OP_MUL: return mul(replace(A(n), target, with), replace(B(n), target, with));
        case OP_POW: return pw(replace(A(n), target, with), replace(B(n), target, with));
        case OP_FN: return fn((uint8_t)Y(n), replace(A(n), target, with));
        default: return n;
    }
}

/* Distribute products over sums and expand positive integer powers of sums (up to the 12th power). */
static nid expand_product(nid a, nid b) {
    if (!a || !b) return 0;
    if (OP(a) == OP_ADD) return add(expand_product(A(a), b), expand_product(B(a), b));
    if (OP(b) == OP_ADD) return add(expand_product(a, A(b)), expand_product(a, B(b)));
    return mul(a, b);
}

static nid expand(nid n) {
    if (!n) return 0;
    switch (OP(n)) {
        case OP_ADD: return add(expand(A(n)), expand(B(n)));
        case OP_MUL: return expand_product(expand(A(n)), expand(B(n)));
        case OP_POW:
            if (OP(A(n)) == OP_ADD && is_int(B(n)) && X(B(n)) > 1 && X(B(n)) <= 12) {
                nid inner = expand(A(n)), r = inner;
                for (int32_t k = 1; k < X(B(n)); ++k) r = expand_product(r, inner);
                return r;
            }
            if (OP(A(n)) == OP_ADD && is_int(B(n)) && X(B(n)) < -1 && X(B(n)) >= -12)
                return pw(expand(pw(A(n), inum(-X(B(n))))), NM1);
            return n;
        default:
            return n;
    }
}

/* ---- floating-point evaluation, for numeric answers only ---- */

static bool fe_bad;

static float feval(nid n, nid v, float x) {
    switch (OP(n)) {
        case OP_NUM: return (float)X(n) / (float)Y(n);
        case OP_VAR:
            if (n == v) return x;
            fe_bad = true;
            return 0;
        case OP_CONST: return X(n) == CONST_PI ? 3.14159265f : 2.71828183f;
        case OP_ADD: return feval(A(n), v, x) + feval(B(n), v, x);
        case OP_MUL: return feval(A(n), v, x) * feval(B(n), v, x);
        case OP_POW: {
            float b = feval(A(n), v, x), e = feval(B(n), v, x);
            if (b == 0.0f && e <= 0.0f) {
                fe_bad = true;
                return 0;
            }
            if (b < 0.0f) {
                if (!is_num(B(n))) {
                    fe_bad = true;
                    return 0;
                }
                rat er = rat_val(B(n));
                if (er.q == 1) return powf(b, e);
                if (!(er.q & 1)) {
                    fe_bad = true;
                    return 0;
                }
                float m = powf(-b, e);
                return (er.p & 1) ? -m : m;
            }
            return powf(b, e);
        }
        case OP_FN: {
            float a = feval(A(n), v, x);
            switch (Y(n)) {
                case FN_SIN: return sinf(a);
                case FN_COS: return cosf(a);
                case FN_TAN: return tanf(a);
                case FN_ASIN: case FN_ACOS:
                    if (a < -1.0f || a > 1.0f) break;
                    return Y(n) == FN_ASIN ? asinf(a) : acosf(a);
                case FN_ATAN: return atanf(a);
                case FN_LN:
                    if (a <= 0.0f) break;
                    return logf(a);
                case FN_ABS: return fabsf(a);
                case FN_SINH: return sinhf(a);
                case FN_COSH: return coshf(a);
                case FN_TANH: return tanhf(a);
            }
            fe_bad = true;
            return 0;
        }
        default:
            fe_bad = true;
            return 0;
    }
}
