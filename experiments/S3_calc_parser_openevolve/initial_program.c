/* S3CALC: recursive-descent signed-24-bit integer evaluator for CEmu checks. */
#include <stdbool.h>
#include <stdint.h>
#include <ctype.h>
#include "../../eclipse_common/eclipse_result_block.h"
#include "golden_calc_vectors.h"

#define CALC_MIN (-8388608L)
#define CALC_MAX 8388607L
#define MAX_LITERAL_DIGITS 7

// EVOLVE-BLOCK-START
static const char *cursor;
static bool failed;

static void skip_spaces(void) { while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n') ++cursor; }
static bool in_range(int32_t value) { return value >= CALC_MIN && value <= CALC_MAX; }
static uint32_t magnitude(int32_t value) { return value < 0 ? (uint32_t)(-value) : (uint32_t)value; }

static int32_t parse_sum(void);
static int32_t parse_unary(void);

static int32_t parse_primary(void) {
    skip_spaces();
    if (*cursor == '(') {
        ++cursor;
        int32_t value = parse_sum();
        skip_spaces();
        if (*cursor != ')') failed = true;
        else ++cursor;
        return value;
    }
    if (!isdigit((unsigned char)*cursor)) { failed = true; return 0; }
    int32_t value = 0;
    unsigned int digits = 0;
    while (isdigit((unsigned char)*cursor)) {
        if (++digits > MAX_LITERAL_DIGITS) { failed = true; return 0; }
        value = value * 10 + (*cursor++ - '0');
    }
    if (!in_range(value)) failed = true;
    return value;
}

static int32_t parse_unary(void) {
    skip_spaces();
    if (*cursor == '+') { ++cursor; return parse_unary(); }
    if (*cursor == '-') {
        ++cursor;
        skip_spaces();
        if (isdigit((unsigned char)*cursor)) {
            uint32_t magnitude_value = 0;
            unsigned int digits = 0;
            while (isdigit((unsigned char)*cursor)) {
                if (++digits > MAX_LITERAL_DIGITS) { failed = true; return 0; }
                magnitude_value = magnitude_value * 10u + (uint32_t)(*cursor++ - '0');
            }
            if (magnitude_value > 8388608u) { failed = true; return 0; }
            return -(int32_t)magnitude_value;
        }
        int32_t result = -parse_unary();
        if (!in_range(result)) failed = true;
        return result;
    }
    return parse_primary();
}

static int32_t parse_product(void) {
    int32_t value = parse_unary();
    for (;;) {
        skip_spaces();
        char op = *cursor;
        if (op != '*' && op != '/' && op != '%') return value;
        ++cursor;
        int32_t right = parse_unary();
        if (op == '*') {
            if (right != 0 && magnitude(value) > 8388608u / magnitude(right)) { failed = true; return 0; }
            value *= right;
        } else {
            if (right == 0) { failed = true; return 0; }
            int32_t quotient = value / right;
            value = op == '/' ? quotient : value - quotient * right;
        }
        if (!in_range(value)) failed = true;
    }
}

static int32_t parse_sum(void) {
    int32_t value = parse_product();
    for (;;) {
        skip_spaces();
        char op = *cursor;
        if (op != '+' && op != '-') return value;
        ++cursor;
        int32_t right = parse_product();
        value = op == '+' ? value + right : value - right;
        if (!in_range(value)) failed = true;
    }
}

static int32_t evaluate(const char *expression, bool *is_error) {
    cursor = expression;
    failed = false;
    int32_t value = parse_sum();
    skip_spaces();
    if (*cursor != '\0') failed = true;
    *is_error = failed;
    return value;
}
// EVOLVE-BLOCK-END

int main(void) {
    uint32_t mismatches = 0;
    for (unsigned int i = 0; i < sizeof(calc_vectors) / sizeof(calc_vectors[0]); ++i) {
        bool is_error = false;
        int32_t result = evaluate(calc_vectors[i].expression, &is_error);
        if ((uint8_t)is_error != calc_vectors[i].is_error || (!is_error && result != calc_vectors[i].expected)) ++mismatches;
    }
    eclipse_result_block_begin();
    eclipse_result_block_record("calc_mism", mismatches);
    eclipse_result_block_record("calc_count", sizeof(calc_vectors) / sizeof(calc_vectors[0]));
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
