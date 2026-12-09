/* Host test runner for numeric services */
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include "numeric_services.h"

static int32_t sample_f(int32_t x) {
    return x * x - 100;
}

int main(void) {
    // 1. T046: Unit conversions
    if (convert_temp_c_to_f(-40) != -40 || convert_temp_c_to_f(0) != 32 || convert_temp_c_to_f(100) != 212) return 1;
    if (convert_temp_f_to_c(-40) != -40 || convert_temp_f_to_c(32) != 0 || convert_temp_f_to_c(212) != 100) return 2;
    int32_t l_per_100k = 0;
    if (!convert_reciprocal(30, 235, &l_per_100k) || l_per_100k != 7) return 3;

    // 2. T047: Rational Arithmetic
    rational24_t r1 = { 3000000, 7 }, r2 = { 7, 3000000 }, res_mul;
    if (!rational_mul_cross_cancel(r1, r2, &res_mul) || res_mul.num != 1 || res_mul.den != 1) return 4;
    rational24_t r3 = { 1, 6 }, r4 = { 1, 3 }, res_add;
    if (!rational_add_cross_cancel(r3, r4, &res_add) || res_add.num != 1 || res_add.den != 2) return 5;

    // 3. T048: Decimal Fixed Point
    decimal_fixed_t d1 = { 10, -2 }, d2 = { 20, -2 };
    decimal_fixed_t d3 = decimal_fixed_add(d1, d2);
    if (d3.mantissa != 30 || d3.exponent != -2) return 6;
    decimal_fixed_t d4 = { 125, -2 };
    decimal_fixed_t d5 = decimal_fixed_round(d4, -1, true);
    if (d5.mantissa != 12 || d5.exponent != -1) return 7;

    // 4. T049: Small Systems and Roots
    cramer2x2_result_t sys = solve_2x2_system(2, 1, 1, -1, 5, 1);
    if (sys.is_singular || sys.x.num != 2 || sys.x.den != 1 || sys.y.num != 1 || sys.y.den != 1) return 8;
    int32_t root = 0;
    if (!bisection_root_int(sample_f, 0, 20, 1, 20, &root) || root != 10) return 9;

    // 5. T050: Approx Functions & Combinatorics
    int32_t sin30 = cordic_sin_q15(30);
    if (sin30 < 16300 || sin30 > 16450) return 10;
    bool ncr_ovf = false;
    if (ncr_cancellation(20, 10, &ncr_ovf) != 184756 || ncr_ovf) return 11;

    // 6. T051: Intervals
    interval_t i1 = { 10, 20 }, i2 = { 2, 5 }, i_div;
    if (!interval_div(i1, i2, &i_div) || i_div.low != 2 || i_div.high != 10) return 12;
    interval_t i_zero = { -2, 5 };
    if (interval_div(i1, i_zero, &i_div)) return 13;

    return 0;
}
