/* calc/numeric_services/src/numeric_services.h
 * eZ80 C components for ECLIPSE Numeric Services (Lane I: T046-T051).
 */
#ifndef NUMERIC_SERVICES_H
#define NUMERIC_SERVICES_H

#include <stdbool.h>
#include <stdint.h>

#define CALC_INT24_MIN (-8388608L)
#define CALC_INT24_MAX (8388607L)

/* T046: Unit Conversions */
typedef struct {
    int8_t dims[7]; /* L, M, T, I, Theta, N, J */
} dimension_t;

bool dimension_equals(const dimension_t *a, const dimension_t *b);
int32_t convert_temp_c_to_f(int32_t c_deg);
int32_t convert_temp_f_to_c(int32_t f_deg);
bool convert_reciprocal(int32_t val, int32_t constant, int32_t *out_val);

/* T047: Rational Arithmetic */
typedef struct {
    int32_t num;
    int32_t den;
} rational24_t;

int32_t gcd24(int32_t a, int32_t b);
bool rational_mul_cross_cancel(rational24_t a, rational24_t b, rational24_t *out);
bool rational_add_cross_cancel(rational24_t a, rational24_t b, rational24_t *out);

/* T048: Decimal Fixed Point */
typedef struct {
    int32_t mantissa;
    int8_t exponent;
} decimal_fixed_t;

decimal_fixed_t decimal_fixed_add(decimal_fixed_t a, decimal_fixed_t b);
decimal_fixed_t decimal_fixed_round(decimal_fixed_t a, int8_t target_exp, bool half_even);

/* T049: Small Systems and Roots */
typedef struct {
    rational24_t x;
    rational24_t y;
    int32_t det;
    bool is_singular;
} cramer2x2_result_t;

cramer2x2_result_t solve_2x2_system(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f);
bool bisection_root_int(int32_t (*f)(int32_t), int32_t a, int32_t b, int32_t tol, int32_t max_iter, int32_t *root_out);

/* T050: Approx Functions & Combinatorics */
int32_t cordic_sin_q15(int32_t angle_deg);
int32_t ncr_cancellation(int32_t n, int32_t r, bool *overflow);

/* T051: Intervals */
typedef struct {
    int32_t low;
    int32_t high;
} interval_t;

bool interval_div(interval_t a, interval_t b, interval_t *out);

#endif
