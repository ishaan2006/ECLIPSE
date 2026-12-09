/* calc/numeric_services/src/numeric_services.c
 * Core numeric routines implemented for eZ80 24-bit architecture.
 */
#include "numeric_services.h"

// EVOLVE-BLOCK-START
/* T046: Unit Conversions */
bool dimension_equals(const dimension_t *a, const dimension_t *b) {
    for (int i = 0; i < 7; ++i) {
        if (a->dims[i] != b->dims[i]) return false;
    }
    return true;
}

int32_t convert_temp_c_to_f(int32_t c_deg) {
    /* F = C * 9 / 5 + 32 */
    return (c_deg * 9) / 5 + 32;
}

int32_t convert_temp_f_to_c(int32_t f_deg) {
    /* C = (F - 32) * 5 / 9 */
    return ((f_deg - 32) * 5) / 9;
}

bool convert_reciprocal(int32_t val, int32_t constant, int32_t *out_val) {
    if (val == 0) return false;
    *out_val = constant / val;
    return true;
}

/* T047: Rational Arithmetic */
int32_t gcd24(int32_t a, int32_t b) {
    unsigned x = a < 0 ? -a : a;
    unsigned y = b < 0 ? -b : b;
    unsigned t;
    unsigned sh = 0;
    if (!x || !y) return x | y;
    for (; !((x | y) & 1); ++sh) { x >>= 1; y >>= 1; }
    while (!(x & 1)) x >>= 1;
    do {
        while (!(y & 1)) y >>= 1;
        if (x > y) { t = x; x = y; y = t; }
        y -= x;
    } while (y);
    return (int32_t)(x << sh);
}

bool rational_mul_cross_cancel(rational24_t a, rational24_t b, rational24_t *out) {
    int32_t g1 = gcd24(a.num, b.den);
    int32_t g2 = gcd24(b.num, a.den);
    int32_t n1 = a.num / g1;
    int32_t d2 = b.den / g1;
    int32_t n2 = b.num / g2;
    int32_t d1 = a.den / g2;

    int32_t num = n1 * n2;
    int32_t den = d1 * d2;

    if (den == 0) return false;
    if (den < 0) { num = -num; den = -den; }
    out->num = num;
    out->den = den;
    return true;
}

bool rational_add_cross_cancel(rational24_t a, rational24_t b, rational24_t *out) {
    int32_t g = gcd24(a.den, b.den);
    int32_t d1_p = a.den / g;
    int32_t d2_p = b.den / g;

    int32_t t1 = a.num * d2_p;
    int32_t t2 = b.num * d1_p;
    int32_t t = t1 + t2;

    int32_t g2 = gcd24(t, g);
    out->num = t / g2;
    out->den = (d1_p * b.den) / g2;
    if (out->den < 0) { out->num = -out->num; out->den = -out->den; }
    return true;
}

/* T048: Decimal Fixed Point */
static int32_t ipow10(int n) {
    int32_t p = 1;
    while (n-- > 0) p *= 10;
    return p;
}

decimal_fixed_t decimal_fixed_add(decimal_fixed_t a, decimal_fixed_t b) {
    if (a.exponent == b.exponent) {
        decimal_fixed_t res = { a.mantissa + b.mantissa, a.exponent };
        return res;
    }
    if (a.exponent < b.exponent) {
        int diff = b.exponent - a.exponent;
        decimal_fixed_t res = { a.mantissa + b.mantissa * ipow10(diff), a.exponent };
        return res;
    } else {
        int diff = a.exponent - b.exponent;
        decimal_fixed_t res = { a.mantissa * ipow10(diff) + b.mantissa, b.exponent };
        return res;
    }
}

decimal_fixed_t decimal_fixed_round(decimal_fixed_t a, int8_t target_exp, bool half_even) {
    if (a.exponent >= target_exp) {
        int diff = a.exponent - target_exp;
        decimal_fixed_t res = { a.mantissa * ipow10(diff), target_exp };
        return res;
    }
    int diff = target_exp - a.exponent;
    int32_t div = ipow10(diff);
    int32_t sign = a.mantissa < 0 ? -1 : 1;
    int32_t mag = a.mantissa < 0 ? -a.mantissa : a.mantissa;
    int32_t q = mag / div;
    int32_t r = mag % div;

    if (half_even) {
        int32_t half = div / 2;
        if (r > half || (r == half && (q % 2 != 0))) q++;
    } else {
        if (r * 2 >= div) q++;
    }
    decimal_fixed_t res = { sign * q, target_exp };
    return res;
}

/* T049: Small Systems and Roots */
cramer2x2_result_t solve_2x2_system(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f) {
    cramer2x2_result_t res;
    int32_t det = a * d - b * c;
    res.det = det;
    if (det == 0) {
        res.is_singular = true;
        res.x.num = 0; res.x.den = 1;
        res.y.num = 0; res.y.den = 1;
        return res;
    }
    res.is_singular = false;
    int32_t det_x = e * d - b * f;
    int32_t det_y = a * f - e * c;

    int32_t gx = gcd24(det_x, det);
    res.x.num = det_x / gx;
    res.x.den = det / gx;
    if (res.x.den < 0) { res.x.num = -res.x.num; res.x.den = -res.x.den; }

    int32_t gy = gcd24(det_y, det);
    res.y.num = det_y / gy;
    res.y.den = det / gy;
    if (res.y.den < 0) { res.y.num = -res.y.num; res.y.den = -res.y.den; }

    return res;
}

bool bisection_root_int(int32_t (*f)(int32_t), int32_t a, int32_t b, int32_t tol, int32_t max_iter, int32_t *root_out) {
    int32_t fa = f(a);
    int32_t fb = f(b);
    if ((fa > 0 && fb > 0) || (fa < 0 && fb < 0)) return false; /* No bracket */

    int32_t low = a < b ? a : b;
    int32_t high = a < b ? b : a;
    int32_t flow = a < b ? fa : fb;

    for (int i = 0; i < max_iter; ++i) {
        int32_t mid = low + (high - low) / 2;
        int32_t fmid = f(mid);
        if (fmid == 0 || (high - low) <= tol) {
            *root_out = mid;
            return true;
        }
        if ((flow > 0 && fmid < 0) || (flow < 0 && fmid > 0)) {
            high = mid;
        } else {
            low = mid;
            flow = fmid;
        }
    }
    *root_out = low + (high - low) / 2;
    return true;
}

/* T050: Approx Functions & Combinatorics */
/* CORDIC arctan LUT in fixed-point 16.16 */
static const int32_t CORDIC_ATAN_TABLE[12] = {
    2949120, /* 45.0 deg in 16.16 */
    1740967, /* 26.565 deg */
    919879,  /* 14.036 deg */
    466945,  /* 7.125 deg */
    234379,  /* 3.576 deg */
    117304,  /* 1.790 deg */
    58666,   /* 0.895 deg */
    29335,   /* 0.448 deg */
    14668,   /* 0.224 deg */
    7334,    /* 0.112 deg */
    3667,    /* 0.056 deg */
    1833     /* 0.028 deg */
};

int32_t cordic_sin_q15(int32_t angle_deg) {
    /* Angle in integer degrees 0..90, returns sin * 32768 */
    int32_t x = 19898; /* K = 0.60725 in Q15 */
    int32_t y = 0;
    int32_t z = angle_deg * 65536;

    for (int i = 0; i < 12; ++i) {
        int32_t d = (z >= 0) ? 1 : -1;
        int32_t x_new = x - d * (y >> i);
        int32_t y_new = y + d * (x >> i);
        int32_t z_new = z - d * CORDIC_ATAN_TABLE[i];
        x = x_new;
        y = y_new;
        z = z_new;
    }
    return y;
}

int32_t ncr_cancellation(int32_t n, int32_t r, bool *overflow) {
    *overflow = false;
    if (r < 0 || r > n) return 0;
    if (r == 0 || r == n) return 1;
    if (r > n / 2) r = n - r;

    int32_t res = 1;
    for (int32_t i = 1; i <= r; ++i) {
        int32_t num = n - r + i;
        int32_t den = i;
        int32_t g = gcd24(num, den);
        num /= g;
        den /= g;

        int32_t g_res = gcd24(res, den);
        res /= g_res;
        den /= g_res;

        res *= num;
        if (den > 1) res /= den;
        if (res > CALC_INT24_MAX) {
            *overflow = true;
            return 0;
        }
    }
    return res;
}

/* T051: Intervals */
bool interval_div(interval_t a, interval_t b, interval_t *out) {
    if (b.low <= 0 && b.high >= 0) return false; /* Singularity: contains zero */

    int32_t p1 = a.low / b.high;
    int32_t p2 = a.low / b.low;
    int32_t p3 = a.high / b.high;
    int32_t p4 = a.high / b.low;

    int32_t min = p1;
    if (p2 < min) min = p2;
    if (p3 < min) min = p3;
    if (p4 < min) min = p4;

    int32_t max = p1;
    if (p2 > max) max = p2;
    if (p3 > max) max = p3;
    if (p4 > max) max = p4;

    out->low = min;
    out->high = max;
    return true;
}
// EVOLVE-BLOCK-END

