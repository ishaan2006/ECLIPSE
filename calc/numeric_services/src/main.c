/* calc/numeric_services/src/main.c
 * CEmu verification harness for Lane I Numeric Services (T046-T051).
 */
#include <stdbool.h>
#include <stdint.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "numeric_services.h"

/* Simple test function for root finding: f(x) = x^2 - 100 on [0, 20] -> root = 10 */
static int32_t sample_f(int32_t x) {
    return x * x - 100;
}

int main(void) {
    uint32_t total_tests = 0;
    uint32_t passed_tests = 0;

    /* 1. T046: Unit conversions */
    total_tests++;
    if (convert_temp_c_to_f(-40) == -40 && convert_temp_c_to_f(0) == 32 && convert_temp_c_to_f(100) == 212) {
        passed_tests++;
    }

    total_tests++;
    if (convert_temp_f_to_c(-40) == -40 && convert_temp_f_to_c(32) == 0 && convert_temp_f_to_c(212) == 100) {
        passed_tests++;
    }

    total_tests++;
    int32_t l_per_100k = 0;
    if (convert_reciprocal(30, 235, &l_per_100k) && l_per_100k == 7) {
        passed_tests++;
    }

    /* 2. T047: Rational Arithmetic Cross-cancellation */
    total_tests++;
    rational24_t r1 = { 3000000, 7 };
    rational24_t r2 = { 7, 3000000 };
    rational24_t res_mul;
    if (rational_mul_cross_cancel(r1, r2, &res_mul) && res_mul.num == 1 && res_mul.den == 1) {
        passed_tests++;
    }

    total_tests++;
    rational24_t r3 = { 1, 6 };
    rational24_t r4 = { 1, 3 };
    rational24_t res_add;
    if (rational_add_cross_cancel(r3, r4, &res_add) && res_add.num == 1 && res_add.den == 2) {
        passed_tests++;
    }

    /* 3. T048: Decimal Fixed Point */
    total_tests++;
    decimal_fixed_t d1 = { 10, -2 }; /* 0.10 */
    decimal_fixed_t d2 = { 20, -2 }; /* 0.20 */
    decimal_fixed_t d3 = decimal_fixed_add(d1, d2);
    if (d3.mantissa == 30 && d3.exponent == -2) {
        passed_tests++;
    }

    total_tests++;
    decimal_fixed_t d_rnd = { 125, -2 }; /* 1.25 -> round to -1 with half_even => 1.2 (12, -1) */
    decimal_fixed_t d_res = decimal_fixed_round(d_rnd, -1, true);
    if (d_res.mantissa == 12 && d_res.exponent == -1) {
        passed_tests++;
    }

    /* 4. T049: Small Systems & Roots */
    total_tests++;
    cramer2x2_result_t sys_res = solve_2x2_system(2, 1, 1, -1, 5, 1);
    if (!sys_res.is_singular && sys_res.x.num == 2 && sys_res.x.den == 1 && sys_res.y.num == 1 && sys_res.y.den == 1) {
        passed_tests++;
    }

    total_tests++;
    cramer2x2_result_t sing_res = solve_2x2_system(2, 4, 1, 2, 6, 3);
    if (sing_res.is_singular) {
        passed_tests++;
    }

    total_tests++;
    int32_t root = 0;
    if (bisection_root_int(sample_f, 0, 20, 0, 24, &root) && root == 10) {
        passed_tests++;
    }

    /* 5. T050: Approx Functions & Combinatorics */
    total_tests++;
    int32_t sin30 = cordic_sin_q15(30); /* sin(30 deg) = 0.5 -> 16384 in Q15 */
    if (sin30 >= 16300 && sin30 <= 16450) {
        passed_tests++;
    }

    total_tests++;
    bool overflow = false;
    int32_t ncr_res = ncr_cancellation(20, 10, &overflow);
    if (!overflow && ncr_res == 184756) {
        passed_tests++;
    }

    /* 6. T051: Intervals */
    total_tests++;
    interval_t i1 = { 10, 20 };
    interval_t i2 = { 2, 5 };
    interval_t i_out;
    if (interval_div(i1, i2, &i_out) && i_out.low == 2 && i_out.high == 10) {
        passed_tests++;
    }

    total_tests++;
    interval_t i_zero = { -2, 5 };
    if (!interval_div(i1, i_zero, &i_out)) { /* Must detect singularity and return false */
        passed_tests++;
    }

    /* Record results in ECLIPSE result block */
    eclipse_result_block_begin();
    eclipse_result_block_record("num_passed", passed_tests);
    eclipse_result_block_record("num_total", total_tests);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();

    return 0;
}
