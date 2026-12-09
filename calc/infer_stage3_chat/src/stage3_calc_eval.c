/* calc/infer_stage3_chat/src/stage3_calc_eval.c
   S3CALC evolved recursive-descent signed-24-bit integer evaluator. */

#include "stage3_calc_eval.h"
#include "stage3_cas.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CALC_MIN (-8388608L)
#define CALC_MAX 8388607L
#define MAX_LITERAL_DIGITS 7

static const char *cursor;
static bool failed;
static char last_ans_str[64] = "0";

static bool is_ident_ch(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static void substitute_ans(const char *src, char *dst, size_t cap) {
    size_t i = 0, j = 0;
    while (src[i] != '\0' && j + 1 < cap) {
        if (strncmp(src + i, "ans", 3) == 0 &&
            (i == 0 || !is_ident_ch(src[i - 1])) &&
            !is_ident_ch(src[i + 3])) {
            bool simple_pos = (last_ans_str[0] >= '0' && last_ans_str[0] <= '9');
            for (size_t k = 0; last_ans_str[k] && simple_pos; ++k) {
                if (last_ans_str[k] < '0' || last_ans_str[k] > '9') simple_pos = false;
            }
            if (!simple_pos && j + 1 < cap) dst[j++] = '(';
            for (size_t k = 0; last_ans_str[k] && j + 1 < cap; ++k) {
                dst[j++] = last_ans_str[k];
            }
            if (!simple_pos && j + 1 < cap) dst[j++] = ')';
            i += 3;
        } else {
            dst[j++] = src[i++];
        }
    }
    dst[j] = '\0';
}

static void skip_spaces(void) {
    while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n') ++cursor;
}

static bool in_range(int32_t value) {
    return value >= CALC_MIN && value <= CALC_MAX;
}

static uint32_t magnitude(int32_t value) {
    return value < 0 ? (uint32_t)(-value) : (uint32_t)value;
}

static bool at_digit(void) {
    return *cursor >= '0' && *cursor <= '9';
}

static uint32_t parse_digits(void) {
    uint32_t digits_value = 0;
    unsigned int digits = 0;
    while (at_digit()) {
        if (++digits > MAX_LITERAL_DIGITS) { failed = true; return 0; }
        digits_value = digits_value * 10u + (uint32_t)(*cursor++ - '0');
    }
    return digits_value;
}

static int32_t parse_sum(void);
static int32_t parse_unary(void);

static bool allow_x = false;
static int32_t current_x = 0;

static int32_t parse_primary(void) {
    if (*cursor == '(') {
        ++cursor;
        int32_t value = parse_sum();
        skip_spaces();
        if (*cursor != ')') failed = true;
        else ++cursor;
        return value;
    }
    if (allow_x && *cursor == 'x') {
        ++cursor;
        return current_x;
    }
    if (!at_digit()) { failed = true; return 0; }
    uint32_t literal = parse_digits();
    if (literal > (uint32_t)CALC_MAX) failed = true;
    return (int32_t)literal;
}

static int32_t parse_power(void) {
    int32_t base = parse_primary();
    skip_spaces();
    if (*cursor == '^') {
        ++cursor;
        int32_t exp = parse_unary();
        if (failed || exp < 0 || exp > 30) { failed = true; return 0; }
        int32_t res = 1;
        for (int32_t i = 0; i < exp; ++i) {
            if (res != 0 && magnitude(base) > 8388608u / magnitude(res)) {
                failed = true;
                return 0;
            }
            res *= base;
            if (!in_range(res)) { failed = true; return 0; }
        }
        return res;
    }
    return base;
}

static int32_t parse_unary(void) {
    skip_spaces();
    if (*cursor == '+') { ++cursor; return parse_unary(); }
    if (*cursor == '-') {
        ++cursor;
        skip_spaces();
        if (at_digit()) {
            uint32_t magnitude_value = parse_digits();
            if (magnitude_value > 8388608u) failed = true;
            return -(int32_t)magnitude_value;
        }
        int32_t result = -parse_unary();
        if (!in_range(result)) failed = true;
        return result;
    }
    return parse_power();
}

static int32_t parse_product(void) {
    int32_t value = parse_unary();
    for (;;) {
        skip_spaces();
        char op = *cursor;
        if (op == 'x' && allow_x) {
            int32_t right = parse_power();
            if (right != 0 && magnitude(value) > 8388608u / magnitude(right)) { failed = true; return 0; }
            value *= right;
            if (!in_range(value)) failed = true;
            continue;
        }
        if (op != '*' && op != '/' && op != '%') return value;
        ++cursor;
        int32_t right = parse_unary();
        if (op == '*') {
            if (right != 0 && magnitude(value) > 8388608u / magnitude(right)) { failed = true; return 0; }
            value *= right;
        } else {
            if (right == 0) { failed = true; return 0; }
            if (allow_x && op == '/' && (value % right) != 0) { failed = true; return 0; }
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

static int32_t eval_gcd_vals(int32_t a, int32_t b) {
    uint32_t ua = magnitude(a), ub = magnitude(b);
    while (ub != 0) {
        uint32_t t = ua % ub;
        ua = ub;
        ub = t;
    }
    return (int32_t)ua;
}

static bool eval_two_int_fn(const char *p, int32_t *a_out, int32_t *b_out) {
    cursor = p;
    failed = false;
    skip_spaces();
    if (*cursor == '(') ++cursor;
    int32_t a = parse_sum();
    skip_spaces();
    if (failed || *cursor != ',') return false;
    ++cursor;
    int32_t b = parse_sum();
    skip_spaces();
    if (*cursor == ')') ++cursor;
    skip_spaces();
    if (failed || *cursor != '\0') return false;
    *a_out = a;
    *b_out = b;
    return true;
}

static bool eval_isprime(const char *p, int32_t *result_out) {
    cursor = p;
    failed = false;
    skip_spaces();
    if (*cursor == '(') ++cursor;
    int32_t n = parse_sum();
    skip_spaces();
    if (*cursor == ')') ++cursor;
    skip_spaces();
    if (failed || *cursor != '\0') return false;
    if (n < 2) { *result_out = 0; return true; }
    if (n == 2) { *result_out = 1; return true; }
    if ((n & 1) == 0) { *result_out = 0; return true; }
    for (int32_t d = 3; d <= 46340 && d * d <= n; d += 2) {
        if ((n % d) == 0) { *result_out = 0; return true; }
    }
    *result_out = 1;
    return true;
}

bool stage3_eval_calc_expression(const char *expr, int32_t *result_out) {
    if (!expr || !result_out) return false;
    char sub_buf[128];
    substitute_ans(expr, sub_buf, sizeof(sub_buf));
    cursor = sub_buf;
    failed = false;
    skip_spaces();
    bool ok = false;
    if (strncmp(cursor, "gcd", 3) == 0 && (cursor[3] == ' ' || cursor[3] == '(')) {
        int32_t a = 0, b = 0;
        if (eval_two_int_fn(cursor + 3, &a, &b)) {
            *result_out = eval_gcd_vals(a, b);
            ok = true;
        }
    } else if (strncmp(cursor, "lcm", 3) == 0 && (cursor[3] == ' ' || cursor[3] == '(')) {
        int32_t a = 0, b = 0;
        if (eval_two_int_fn(cursor + 3, &a, &b) && a != 0 && b != 0) {
            int32_t g = eval_gcd_vals(a, b);
            int64_t l = ((int64_t)magnitude(a) / g) * (int64_t)magnitude(b);
            if (l <= CALC_MAX) {
                *result_out = (int32_t)l;
                ok = true;
            }
        }
    } else if (strncmp(cursor, "isprime", 7) == 0 && (cursor[7] == ' ' || cursor[7] == '(')) {
        ok = eval_isprime(cursor + 7, result_out);
    } else {
        int32_t value = parse_sum();
        skip_spaces();
        if (*cursor != '\0') failed = true;
        if (!failed && in_range(value)) {
            *result_out = value;
            ok = true;
        }
    }
    if (ok) {
        snprintf(last_ans_str, sizeof(last_ans_str), "%ld", (long)*result_out);
    }
    return ok;
}

static void strip_spaces_copy(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] != '\0' && j + 1 < cap; ++i) {
        if (src[i] != ' ' && src[i] != '\t') {
            dst[j++] = src[i];
        }
    }
    dst[j] = '\0';
}

/* ---- Pure int32_t Q12 fixed-point evaluator (no int64_t/libm bloat on eZ80) ---- */



static void fmt_frac_buf(int64_t num, int64_t den, char *buf, size_t cap);

static void fmt_wide(int64_t value, char buf[22]) {
    char digits[20];
    size_t count = 0;
    uint64_t mag = value < 0 ? 0 - (uint64_t)value : (uint64_t)value;
    do {
        digits[count++] = (char)('0' + mag % 10);
        mag /= 10;
    } while (mag);
    if (value < 0) *buf++ = '-';
    while (count) *buf++ = digits[--count];
    *buf = '\0';
}

static void fmt_frac_buf(int64_t num, int64_t den, char *buf, size_t cap) {
    int64_t a = num < 0 ? -num : num;
    int64_t b = den < 0 ? -den : den;
    while (b) {
        int64_t rem = a % b;
        a = b;
        b = rem;
    }
    if (den < 0) a = -a;
    num /= a;
    den /= a;
    char numerator[22], denominator[22];
    fmt_wide(num, numerator);
    fmt_wide(den, denominator);
    if (den == 1) snprintf(buf, cap, "%s", numerator);
    else snprintf(buf, cap, "%s/%s", numerator, denominator);
}

/* Keep reduced components in signed 32 bits so products and sums fit int64_t. */
struct rational { int32_t num, den; };

static struct rational rational_make(int64_t num, int64_t den) {
    if (!den) return (struct rational){0, 0};
    if (!num) return (struct rational){0, 1};
    int64_t a = num < 0 ? -num : num;
    int64_t b = den < 0 ? -den : den;
    while (b) {
        int64_t rem = a % b;
        a = b;
        b = rem;
    }
    if (den < 0) a = -a;
    num /= a;
    den /= a;
    if (num < -INT32_MAX || num > INT32_MAX || den > INT32_MAX)
        return (struct rational){0, 0};
    return (struct rational){(int32_t)num, (int32_t)den};
}

static struct rational rational_op(struct rational a, struct rational b, char op) {
    if (!a.den || !b.den) return (struct rational){0, 0};
    if (op == '*') return rational_make((int64_t)a.num * b.num, (int64_t)a.den * b.den);
    if (op == '/') return rational_make((int64_t)a.num * b.den, (int64_t)a.den * b.num);
    int64_t lhs = (int64_t)a.num * b.den, rhs = (int64_t)b.num * a.den;
    return rational_make(op == '+' ? lhs + rhs : lhs - rhs, (int64_t)a.den * b.den);
}

static bool parse_int_from(const char **p, int32_t *val) {
    const char *s = *p;
    int sgn = 1;
    if (*s == '-') { sgn = -1; ++s; }
    else if (*s == '+') { ++s; }
    if (*s < '0' || *s > '9') return false;
    int64_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + (*s++ - '0');
        if (v > CALC_MAX) return false;
    }
    *val = (int32_t)(sgn * v);
    *p = s;
    return true;
}

static uint32_t isqrt32(uint32_t n) {
    uint32_t res = 0;
    uint32_t bit = 1UL << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

enum { MATRIX_ROWS = 6, MATRIX_COLS = 2 * MATRIX_ROWS };
struct rational_matrix {
    struct rational entries[MATRIX_ROWS][MATRIX_COLS];
    int rows, cols;
};

/* Scratch matrices for the matrix commands (static: too large for the 4 KB stack). */
#define MATRIX_SLOTS 10
static struct rational_matrix matrix_workspace[MATRIX_SLOTS];

static bool parse_rational(const char **input, struct rational *value) {
    int32_t num, den = 1;
    if (!parse_int_from(input, &num)) return false;
    if (**input == '/') {
        ++*input;
        if (!parse_int_from(input, &den) || !den) return false;
    }
    *value = rational_make(num, den);
    return true;
}

static bool parse_rational_matrix(const char **input, struct rational_matrix *m) {
    const char *s = *input;
    if (*s++ != '[') return false;
    m->rows = m->cols = 0;
    do {
        if (*s++ != '[' || m->rows == MATRIX_ROWS) return false;
        int cols = 0;
        do {
            if (cols == MATRIX_COLS || !parse_rational(&s, &m->entries[m->rows][cols])) return false;
            ++cols;
            if (*s != ',') break;
            ++s;
        } while (true);
        if (*s++ != ']' || (m->rows && m->cols != cols)) return false;
        m->cols = cols;
        ++m->rows;
        if (*s != ',') break;
        ++s;
    } while (true);
    if (*s++ != ']') return false;
    *input = s;
    return true;
}

static bool write_matrix(const struct rational_matrix *m, int first, bool legacy,
                          char *out, uint8_t cap) {
    const char *left = legacy ? "(" : "[";
    const char *right = legacy ? ")" : "]";
    size_t pos = 0;
    for (int row = 0; row < m->rows; ++row) {
        for (int col = first; col < m->cols; ++col) {
            char value[44];
            struct rational v = m->entries[row][col];
            fmt_frac_buf(v.num, v.den, value, sizeof(value));
            int n = snprintf(out + pos, cap - pos, "%s%s%s%s",
                             row == 0 && col == first ? left : col == first ? "" : ",",
                             col == first ? left : "", value, col == m->cols - 1 ? right : "");
            if (n < 0 || (size_t)n >= cap - pos) return false;
            pos += (size_t)n;
        }
        if (row != m->rows - 1) {
            if (cap - pos < 2) return false;
            out[pos++] = ',';
        }
    }
    return snprintf(out + pos, cap - pos, "%s", right) == 1 && cap - pos > 1;
}

static bool format_matrix(const struct rational_matrix *m, int first, bool legacy,
                          char *out, uint8_t cap) {
    if (write_matrix(m, first, legacy, out, cap)) return true;
    return snprintf(out, cap, "matrix result too long") < cap;
}

/* Reduce an augmented matrix, pivoting only in its coefficient columns. */
static int reduce_matrix(struct rational_matrix *m, int columns, int pivots[MATRIX_ROWS]) {
    int rank = 0;
    for (int col = 0; col < columns && rank < m->rows; ++col) {
        int pivot = rank;
        while (pivot < m->rows && !m->entries[pivot][col].num) ++pivot;
        if (pivot == m->rows) continue;

        struct rational scale = m->entries[pivot][col];
        for (int k = col; k < m->cols; ++k) {
            struct rational orig = m->entries[rank][k];
            struct rational v = rational_op(m->entries[pivot][k], scale, '/');
            if (!v.den) return -1;
            m->entries[pivot][k] = orig;
            m->entries[rank][k] = v;
        }
        for (int row = 0; row < m->rows; ++row) {
            if (row == rank) continue;
            struct rational factor = m->entries[row][col];
            if (!factor.num) continue;
            for (int k = col; k < m->cols; ++k) {
                struct rational product = rational_op(factor, m->entries[rank][k], '*');
                struct rational v = rational_op(m->entries[row][k], product, '-');
                if (!v.den) return -1;
                m->entries[row][k] = v;
            }
        }
        pivots[rank++] = col;
    }
    return rank;
}

static void null_vector(const struct rational_matrix *rref, const int pivots[MATRIX_ROWS],
                        int rank, int free_col, struct rational vector[MATRIX_COLS]) {
    for (int col = 0; col < rref->cols; ++col)
        vector[col] = (struct rational){col == free_col, 1};
    for (int row = 0; row < rank; ++row) {
        vector[pivots[row]] = rref->entries[row][free_col];
        vector[pivots[row]].num = -vector[pivots[row]].num;
    }
}

enum matrix_reduction {
    MATRIX_RREF, MATRIX_RANK, MATRIX_INVERSE, MATRIX_SOLVE, MATRIX_NULL,
    MATRIX_ROWSPACE, MATRIX_COLSPACE, MATRIX_EIGENSPACE, MATRIX_LSQ
};

static void normal_equations(struct rational_matrix *m) {
    struct rational_matrix *const normal = &matrix_workspace[0];
    normal->rows = m->cols - 1;
    normal->cols = m->cols;
    for (int row = 0; row < normal->rows; ++row) {
        for (int col = 0; col < normal->cols; ++col) {
            struct rational sum = {0, 1};
            for (int k = 0; k < m->rows; ++k) {
                sum = rational_op(sum, rational_op(m->entries[k][row], m->entries[k][col], '*'), '+');
            }
            normal->entries[row][col] = sum;
        }
    }
    *m = *normal;
}

static bool eval_matrix_reduction(const char *expr, enum matrix_reduction op, char *out, uint8_t cap) {
    struct rational_matrix *const m = &matrix_workspace[1]; struct rational_matrix *const basis = &matrix_workspace[2];
    if (!parse_rational_matrix(&expr, m)) return false;
    if (op == MATRIX_EIGENSPACE) {
        struct rational lambda;
        if (m->rows != m->cols || *expr++ != ',' || !parse_rational(&expr, &lambda)) return false;
        for (int row = 0; row < m->rows; ++row)
            m->entries[row][row] = rational_op(m->entries[row][row], lambda, '-');
        op = MATRIX_NULL;
    }
    if (*expr) return false;
    if (op == MATRIX_LSQ) {
        if (m->cols < 2 || m->cols > MATRIX_ROWS + 1) return false;
        normal_equations(m);
        op = MATRIX_SOLVE;
    }
    for (int row = 0; row < m->rows; ++row)
        for (int col = 0; col < m->cols; ++col)
            if (!m->entries[row][col].den) return snprintf(out, cap, "matrix arithmetic overflow") < cap;
    int columns = m->cols;
    if (op == MATRIX_INVERSE) {
        if (columns != m->rows) return false;
        for (int row = 0; row < m->rows; ++row) {
            for (int col = 0; col < columns; ++col)
                m->entries[row][columns + col] = (struct rational){row == col, 1};
        }
        m->cols += columns;
    } else if (op == MATRIX_SOLVE) {
        if (--columns == 0) return false;
    }
    if (op == MATRIX_COLSPACE) *basis = *m;
    int pivots[MATRIX_ROWS];
    int rank = reduce_matrix(m, columns, pivots);
    if (rank < 0) return snprintf(out, cap, "matrix arithmetic overflow") < cap;
    if (op == MATRIX_RANK) return snprintf(out, cap, "%d", rank) < cap;
    if (op == MATRIX_RREF) return format_matrix(m, 0, false, out, cap);
    if (op == MATRIX_INVERSE) {
        if (rank != columns) return snprintf(out, cap, "singular") < cap;
        return format_matrix(m, columns, columns == 2, out, cap);
    }
    if (op == MATRIX_SOLVE) {
        for (int row = rank; row < m->rows; ++row)
            if (m->entries[row][columns].num) return snprintf(out, cap, "no solution") < cap;
        if (rank != columns) {
            const char prefix[] = "free vars; rref ";
            size_t len = sizeof(prefix) - 1;
            if (cap <= len) return false;
            memcpy(out, prefix, len);
            return format_matrix(m, 0, false, out + len, (uint8_t)(cap - len));
        }
        m->rows = rank;
        return format_matrix(m, columns, false, out, cap);
    }

    if (op == MATRIX_ROWSPACE || op == MATRIX_COLSPACE) {
        if (!rank) return snprintf(out, cap, "[]") < cap;
        if (op == MATRIX_COLSPACE) {
            for (int row = 0; row < m->rows; ++row)
                for (int col = 0; col < rank; ++col)
                    m->entries[row][col] = basis->entries[row][pivots[col]];
            m->cols = rank;
        } else {
            m->rows = rank;
        }
        return format_matrix(m, 0, false, out, cap);
    }

    basis->cols = columns;
    basis->rows = 0;
    if (columns - rank > MATRIX_ROWS) return snprintf(out, cap, "basis too large") < cap;
    int pivot = 0;
    m->cols = columns;
    for (int free_col = 0; free_col < columns; ++free_col) {
        if (pivot < rank && pivots[pivot] == free_col) {
            ++pivot;
            continue;
        }
        null_vector(m, pivots, rank, free_col, basis->entries[basis->rows++]);
    }
    if (!basis->rows) return snprintf(out, cap, "[]") < cap;
    return format_matrix(basis, 0, false, out, cap);
}

enum matrix_operation {
    MATRIX_TRANSPOSE, MATRIX_ADD, MATRIX_SUB, MATRIX_MUL, MATRIX_TRACE,
    MATRIX_DOT, MATRIX_CROSS, MATRIX_PROJ, MATRIX_CHARPOLY, MATRIX_NORM
};

static bool matrix_scalar(struct rational value, char *out, uint8_t cap) {
    if (!value.den) return snprintf(out, cap, "matrix arithmetic overflow") < cap;
    char text[44];
    fmt_frac_buf(value.num, value.den, text, sizeof(text));
    return snprintf(out, cap, "%s", text) < cap;
}

static struct rational vector_dot(const struct rational *a, const struct rational *b, int count) {
    struct rational sum = {0, 1};
    for (int i = 0; i < count; ++i)
        sum = rational_op(sum, rational_op(a[i], b[i], '*'), '+');
    return sum;
}

/* Faddeev-LeVerrier: coefficients of det(lambda*I - A), highest degree first. */
static void characteristic_coeffs(const struct rational_matrix *a, struct rational *coeffs) {
    struct rational_matrix *const current = &matrix_workspace[3]; struct rational_matrix *const next = &matrix_workspace[4];
    int n = a->rows;
    coeffs[0] = (struct rational){1, 1};
    for (int row = 0; row < n; ++row)
        for (int col = 0; col < n; ++col)
            current->entries[row][col] = (struct rational){row == col, 1};
    for (int degree = 1; degree <= n; ++degree) {
        struct rational trace = {0, 1};
        for (int col = 0; col < n; ++col) {
            struct rational column[MATRIX_ROWS];
            for (int row = 0; row < n; ++row) column[row] = current->entries[row][col];
            for (int row = 0; row < n; ++row)
                next->entries[row][col] = vector_dot(a->entries[row], column, n);
            trace = rational_op(trace, next->entries[col][col], '+');
        }
        coeffs[degree] = rational_op(trace, (struct rational){-degree, 1}, '/');
        for (int row = 0; row < n; ++row)
            for (int col = 0; col < n; ++col) {
                current->entries[row][col] = next->entries[row][col];
                if (row == col) current->entries[row][col] =
                    rational_op(current->entries[row][col], coeffs[degree], '+');
            }
    }
}

static bool eval_matrix_operation(const char *expr, enum matrix_operation op, char *out, uint8_t cap) {
    struct rational_matrix *const a = &matrix_workspace[5]; struct rational_matrix *const b = &matrix_workspace[6]; struct rational_matrix *const result = &matrix_workspace[7];
    if (!parse_rational_matrix(&expr, a)) return false;
    result->rows = a->rows;
    result->cols = a->cols;
    if (op == MATRIX_CHARPOLY) {
        if (*expr || a->rows != a->cols) return false;
        characteristic_coeffs(a, result->entries[0]);
        result->rows = 1;
        result->cols = a->cols + 1;
    } else if (op == MATRIX_NORM) {
        if (*expr || a->rows != 1) return false;
        struct rational length_sq = vector_dot(a->entries[0], a->entries[0], a->cols);
        if (!length_sq.den) return matrix_scalar(length_sq, out, cap);
        uint32_t num = isqrt32((uint32_t)length_sq.num), den = isqrt32((uint32_t)length_sq.den);
        if (num * num == (uint32_t)length_sq.num && den * den == (uint32_t)length_sq.den)
            return matrix_scalar((struct rational){(int32_t)num, (int32_t)den}, out, cap);
        char fraction[44];
        fmt_frac_buf(length_sq.num, length_sq.den, fraction, sizeof(fraction));
        return snprintf(out, cap, "sqrt(%s)", fraction) < cap;
    } else if (op == MATRIX_TRANSPOSE) {
        if (*expr || a->cols > MATRIX_ROWS) return false;
        result->rows = a->cols;
        result->cols = a->rows;
        for (int row = 0; row < a->rows; ++row)
            for (int col = 0; col < a->cols; ++col)
                result->entries[col][row] = a->entries[row][col];
    } else if (op == MATRIX_TRACE) {
        if (*expr || a->rows != a->cols) return false;
        struct rational trace = {0, 1};
        for (int row = 0; row < a->rows; ++row)
            trace = rational_op(trace, a->entries[row][row], '+');
        return matrix_scalar(trace, out, cap);
    } else {
        if (*expr++ != ',' || !parse_rational_matrix(&expr, b) || *expr) return false;
        if (op == MATRIX_MUL) {
            if (a->cols != b->rows) return false;
            result->cols = b->cols;
            for (int col = 0; col < b->cols; ++col) {
                struct rational column[MATRIX_ROWS];
                for (int k = 0; k < b->rows; ++k) column[k] = b->entries[k][col];
                for (int row = 0; row < a->rows; ++row)
                    result->entries[row][col] = vector_dot(a->entries[row], column, a->cols);
            }
        } else if (op == MATRIX_ADD || op == MATRIX_SUB) {
            if (a->rows != b->rows || a->cols != b->cols) return false;
            for (int row = 0; row < a->rows; ++row)
                for (int col = 0; col < a->cols; ++col)
                    result->entries[row][col] = rational_op(a->entries[row][col], b->entries[row][col],
                                                          op == MATRIX_ADD ? '+' : '-');
        } else {
            if (a->rows != 1 || b->rows != 1 || a->cols != b->cols) return false;
            const struct rational *u = a->entries[0], *v = b->entries[0];
            if (op == MATRIX_DOT) return matrix_scalar(vector_dot(u, v, a->cols), out, cap);
            if (op == MATRIX_PROJ) {
                struct rational length_sq = vector_dot(v, v, a->cols);
                if (length_sq.den && !length_sq.num) return snprintf(out, cap, "zero direction") < cap;
                struct rational scale = rational_op(vector_dot(u, v, a->cols), length_sq, '/');
                for (int col = 0; col < a->cols; ++col)
                    result->entries[0][col] = rational_op(scale, v[col], '*');
            } else {
                if (a->cols != 3) return false;
                for (int col = 0; col < 3; ++col) {
                    int j = (col + 1) % 3, k = (col + 2) % 3;
                    result->entries[0][col] = rational_op(rational_op(u[j], v[k], '*'),
                                                        rational_op(u[k], v[j], '*'), '-');
                }
            }
        }
    }
    for (int row = 0; row < result->rows; ++row)
        for (int col = 0; col < result->cols; ++col)
            if (!result->entries[row][col].den) return matrix_scalar(result->entries[row][col], out, cap);
    return format_matrix(result, 0, false, out, cap);
}

static int64_t det_rows(int32_t m[MATRIX_ROWS][MATRIX_ROWS], int row, unsigned cols) {
    if (!cols) return 1;
    int64_t det = 0;
    int sign = 1;
    for (int col = 0; col < MATRIX_ROWS; ++col) {
        unsigned bit = 1u << col;
        if (!(cols & bit)) continue;
        if (m[row][col]) det += sign * (int64_t)m[row][col] * det_rows(m, row + 1, cols ^ bit);
        sign = -sign;
    }
    return det;
}

static struct rational rational_det(const struct rational_matrix *m, int row, unsigned cols) {
    if (!cols) return (struct rational){1, 1};
    struct rational det = {0, 1};
    int sign = 1;
    for (int col = 0; col < m->cols; ++col) {
        unsigned bit = 1u << col;
        if (!(cols & bit)) continue;
        struct rational entry = m->entries[row][col];
        if (entry.num) {
            struct rational term = rational_op(entry, rational_det(m, row + 1, cols ^ bit), '*');
            det = rational_op(det, term, sign > 0 ? '+' : '-');
        }
        sign = -sign;
    }
    return det;
}

static bool print_two_eigenvalues(struct rational trace, struct rational det, char *out, uint8_t cap) {
    struct rational disc = rational_op(rational_op(trace, trace, '*'),
                                       rational_op((struct rational){4, 1}, det, '*'), '-');
    if (!disc.den) return matrix_scalar(disc, out, cap);
    uint32_t abs_num = magnitude(disc.num);
    uint32_t num = isqrt32(abs_num), den = isqrt32((uint32_t)disc.den);
    bool real_square = num * num == abs_num && den * den == (uint32_t)disc.den;
    char first[44], second[44];
    if (disc.num >= 0 && real_square) {
        struct rational root = {(int32_t)num, (int32_t)den};
        struct rational left = rational_op(trace, root, '+');
        struct rational right = rational_op(trace, root, '-');
        if (!left.den || !right.den) return matrix_scalar((struct rational){0, 0}, out, cap);
        fmt_frac_buf(left.num, (int64_t)left.den * 2, first, sizeof(first));
        fmt_frac_buf(right.num, (int64_t)right.den * 2, second, sizeof(second));
        return snprintf(out, cap, "%s, %s", first, second) < cap;
    }
    fmt_frac_buf(trace.num, trace.den, first, sizeof(first));
    fmt_frac_buf(abs_num, disc.den, second, sizeof(second));
    return snprintf(out, cap, "(%s+-%ssqrt(%s))/2", first, disc.num < 0 ? "i*" : "", second) < cap;
}

static bool append_eigenvalue(struct rational value, char *out, uint8_t cap, size_t *pos) {
    char fraction[44];
    fmt_frac_buf(value.num, value.den, fraction, sizeof(fraction));
    int n = snprintf(out + *pos, cap - *pos, "%s%s", *pos ? ", " : "", fraction);
    if (n < 0 || (size_t)n >= cap - *pos) return false;
    *pos += (size_t)n;
    return true;
}

static bool eval_eigenvalues(const struct rational_matrix *m, char *out, uint8_t cap) {
    int n = m->rows;
    if (n == 1) return matrix_scalar(m->entries[0][0], out, cap);
    bool lower = true, upper = true;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            if (m->entries[row][col].num && row < col) lower = false;
            if (m->entries[row][col].num && row > col) upper = false;
        }
    }
    if (upper || lower) {
        size_t pos = 0;
        for (int row = 0; row < n; ++row)
            if (!append_eigenvalue(m->entries[row][row], out, cap, &pos)) return false;
        return true;
    }
    struct rational coeffs[MATRIX_ROWS + 1];
    characteristic_coeffs(m, coeffs);
    for (int i = 0; i <= n; ++i)
        if (!coeffs[i].den) return matrix_scalar(coeffs[i], out, cap);

    /* Deflate small integer eigenvalues exactly, then solve the remaining quadratic. */
    size_t pos = 0;
    for (int k = 0; n > 2 && k <= 100; ++k) {
        for (int sign = 1; n > 2 && sign >= -1; sign -= 2) {
            struct rational root = {sign * k, 1};
            while (n > 2) {
                struct rational quotient[MATRIX_ROWS] = {{1, 1}};
                struct rational value = quotient[0];
                for (int i = 1; i <= n; ++i) {
                    value = rational_op(rational_op(value, root, '*'), coeffs[i], '+');
                    if (i < n) quotient[i] = value;
                }
                if (!value.den || value.num) break;
                if (!append_eigenvalue(root, out, cap, &pos)) return false;
                --n;
                memcpy(coeffs, quotient, (size_t)(n + 1) * sizeof(*coeffs));
            }
        }
    }
    if (pos) {
        if (cap - pos <= 2) return false;
        out[pos++] = ',';
        out[pos++] = ' ';
    }
    if (n == 2) {
        coeffs[1].num = -coeffs[1].num;
        return print_two_eigenvalues(coeffs[1], coeffs[2], out + pos, (uint8_t)(cap - pos));
    }
    int prefix = snprintf(out + pos, cap - pos, "roots of coeffs ");
    if (prefix < 0 || (size_t)prefix >= cap - pos) return false;
    pos += (size_t)prefix;
    struct rational_matrix *const coeff_matrix = &matrix_workspace[8];
    coeff_matrix->rows = 1;
    coeff_matrix->cols = n + 1;
    memcpy(coeff_matrix->entries[0], coeffs, (size_t)(n + 1) * sizeof(*coeffs));
    return format_matrix(coeff_matrix, 0, false, out + pos, (uint8_t)(cap - pos));
}

static bool eval_linalg_text(const char *expr, bool eigen, char *out, uint8_t cap) {
    struct rational_matrix *const m = &matrix_workspace[9];
    if (!parse_rational_matrix(&expr, m) || *expr || m->rows != m->cols) return false;
    if (eigen) return eval_eigenvalues(m, out, cap);
    int32_t integers[MATRIX_ROWS][MATRIX_ROWS];
    int64_t limit = INT64_MAX;
    /* Bound the sum by n! times the product of the row maxima. */
    for (int i = 2; i <= m->rows; ++i) limit /= i;
    unsigned cols = (1u << m->cols) - 1;
    /* Keep the wide integer determinant path for matrices without fractions. */
    for (int row = 0; row < m->rows; ++row) {
        uint32_t largest = 0;
        for (int col = 0; col < m->cols; ++col) {
            struct rational v = m->entries[row][col];
            if (v.den != 1) return matrix_scalar(rational_det(m, 0, cols), out, cap);
            integers[row][col] = v.num;
            uint32_t mag = magnitude(v.num);
            if (mag > largest) largest = mag;
        }
        if (!largest) return snprintf(out, cap, "0") < cap;
        limit /= largest;
    }
    if (!limit) return snprintf(out, cap, "matrix arithmetic overflow") < cap;
    char value[22];
    fmt_wide(det_rows(integers, 0, cols), value);
    return snprintf(out, cap, "%s", value) < cap;
}

/* Bounded expression arena, shared by the parser and derivative rules. */

static bool eval_calc_text_inner(const char *expr, char *out, uint8_t max_out);
static bool answered_by_cas;


/* One tool call. Parts separated by '&' run in order and each part's `ans` is the previous result; only the last
   result is returned. "step <command>" prefixes the rule that produced the answer ("method -> result"). */
bool stage3_eval_calc_text(const char *expr, char *out, uint8_t max_out) {
    if (!expr || !out || max_out == 0) return false;
    char part[128], sub_buf[128];
    bool any = false;
    while (*expr) {
        const char *amp = strchr(expr, '&');
        size_t len = amp ? (size_t)(amp - expr) : strlen(expr);
        if (len >= sizeof(part)) return false;
        memcpy(part, expr, len);
        part[len] = '\0';
        expr += len + (amp ? 1 : 0);
        substitute_ans(part, sub_buf, sizeof(sub_buf));
        const char *cmd = sub_buf;
        while (*cmd == ' ') ++cmd;
        bool step = strncmp(cmd, "step ", 5) == 0;
        if (step) cmd += 5;
        answered_by_cas = false;
        if (!eval_calc_text_inner(cmd, out, max_out)) {
            int32_t value;
            if (!stage3_eval_calc_expression(cmd, &value)) return false;
            snprintf(out, max_out, "%ld", (long)value);
        }
        bool from_cas = answered_by_cas && stage3_cas_last_exact()[0] != '\0';
        snprintf(last_ans_str, sizeof(last_ans_str), "%s", from_cas ? stage3_cas_last_exact() : out);
        if (step && from_cas && stage3_cas_last_method()[0]) {
            char result[240];
            snprintf(result, sizeof(result), "%s", out);
            snprintf(out, max_out, "%s -> %s", stage3_cas_last_method(), result);
        }
        any = true;
    }
    return any;
}

static bool eval_calc_text_inner(const char *expr, char *out, uint8_t max_out) {
    if (!expr || !out || max_out == 0) return false;
    out[0] = '\0';
    cursor = expr;
    failed = false;
    skip_spaces();
    static char norm[124];
    if (strncmp(cursor, "det ", 4) == 0 || strncmp(cursor, "eig ", 4) == 0) {
        bool eigen = *cursor == 'e';
        strip_spaces_copy(cursor + 4, norm, sizeof(norm));
        return eval_linalg_text(norm, eigen, out, max_out);
    }
    static const char *const matrix_commands[] = {"rref ", "rank ", "inv ", "linsolve ", "null ", "rowspace ", "colspace ", "eigenspace ", "lsq "};
    for (size_t i = 0; i < sizeof(matrix_commands) / sizeof(*matrix_commands); ++i) {
        size_t len = strlen(matrix_commands[i]);
        if (strncmp(cursor, matrix_commands[i], len) == 0) {
            strip_spaces_copy(cursor + len, norm, sizeof(norm));
            return eval_matrix_reduction(norm, (enum matrix_reduction)i, out, max_out);
        }
    }
    static const char *const matrix_operations[] = {"trans ", "madd ", "msub ", "mmul ", "trace ", "dot ", "cross ", "proj ", "charpoly ", "norm "};
    for (size_t i = 0; i < sizeof(matrix_operations) / sizeof(*matrix_operations); ++i) {
        size_t len = strlen(matrix_operations[i]);
        if (strncmp(cursor, matrix_operations[i], len) == 0) {
            strip_spaces_copy(cursor + len, norm, sizeof(norm));
            return eval_matrix_operation(norm, (enum matrix_operation)i, out, max_out);
        }
    }
    /* Plain integers stay with the 24-bit evaluator (the model was trained on its digit-by-digit results). */
    int32_t value;
    if (stage3_eval_calc_expression(cursor, &value)) return false;
    answered_by_cas = true;
    return stage3_cas_command(cursor, out, max_out);
}
