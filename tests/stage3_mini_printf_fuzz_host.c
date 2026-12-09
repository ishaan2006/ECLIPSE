/* Compare the ECLCHAT mini snprintf against the host libc for every format shape the program uses. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define vsnprintf mini_vsnprintf
#define snprintf mini_snprintf
#include "../calc/infer_stage3_chat/src/stage3_mini_printf.c"
#undef vsnprintf
#undef snprintf

static int mismatches;
#define CHECK_SAME(capacity, ...) do { \
    char expected_text[64], actual_text[64]; \
    memset(expected_text, 'x', sizeof expected_text); memset(actual_text, 'x', sizeof actual_text); \
    int expected_length = snprintf(expected_text, capacity, __VA_ARGS__); \
    int actual_length = mini_snprintf(actual_text, capacity, __VA_ARGS__); \
    if (expected_length != actual_length || memcmp(expected_text, actual_text, sizeof actual_text)) { \
        ++mismatches; printf("MISMATCH %s: libc[%d]='%s' mini[%d]='%s'\n", #__VA_ARGS__, expected_length, expected_text, actual_length, actual_text); } \
} while (0)

int main(void) {
    const long values[] = {0, 1, -1, 7, -7, 42, -42, 99, 100, 123456, -123456, 2147483647L, -2147483647L};
    const char *texts[] = {"", "a", "hello", "x^2+1"};
    for (size_t v = 0; v < sizeof values / sizeof *values; ++v) {
        for (size_t capacity = 0; capacity < 20; capacity += (capacity < 6 ? 1 : 7)) {
            CHECK_SAME(capacity, "%ld", values[v]);
            CHECK_SAME(capacity, "%+ld", values[v]);
            CHECK_SAME(capacity, "%02ld", values[v]);
            CHECK_SAME(capacity, "%04ld", values[v]);
            CHECK_SAME(capacity, "%06ld", values[v]);
            CHECK_SAME(capacity, "%d", (int)values[v] % 100000);
            CHECK_SAME(capacity, "%2d", (int)values[v] % 1000);
            CHECK_SAME(capacity, "x^%d", (int)values[v] % 100);
            CHECK_SAME(capacity, "%-6ld|", values[v]);
            CHECK_SAME(capacity, "%8ld", values[v]);
            CHECK_SAME(capacity, "%.3ld", values[v]);
            CHECK_SAME(capacity, "%lu", (unsigned long)values[v]);
            CHECK_SAME(capacity, "%u", (unsigned)(values[v] & 0xFFFF));
            CHECK_SAME(capacity, "%cx^%d", (values[v] & 1) ? '-' : '+', (int)values[v] % 50);
            for (size_t t = 0; t < sizeof texts / sizeof *texts; ++t) {
                CHECK_SAME(capacity, "%s", texts[t]);
                CHECK_SAME(capacity, "%s%+ld*x", texts[t], values[v]);
                CHECK_SAME(capacity, "(%sx%c%ld)", texts[t], (values[v] & 1) ? '-' : '+', values[v]);
                CHECK_SAME(capacity, "%s -> x=%s", texts[t], texts[(t + 1) % 4]);
                CHECK_SAME(capacity, "Step: %.*s", (int)(values[v] & 3), texts[t]);
                CHECK_SAME(capacity, "%.2s|%5s|%-5s|", texts[t], texts[t], texts[t]);
                CHECK_SAME(capacity, "100%% %s", texts[t]);
            }
        }
    }
    printf("mismatches=%d\n", mismatches);
    return mismatches != 0;
}
