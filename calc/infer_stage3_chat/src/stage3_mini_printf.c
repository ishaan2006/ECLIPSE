/* Minimal snprintf for ECLCHAT. The libc printf costs about 6 KB of the program image, and the
   program image must fit in free RAM (ERROR: MEMORY otherwise, see docs/device_build_regression.md).
   Supported: flags "-", "+", " ", "0"; width and precision (digits or "*"); length "l";
   conversions d, i, u, c, s and "%%". Anything else is copied literally so a wrong format shows up
   in the output instead of being hidden. The return value is the length the full output would have. */
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    char *buffer;
    size_t capacity_including_terminator;
    size_t characters_that_would_be_written;
} output_sink_t;

static void put_character_into_sink(output_sink_t *sink, char character) {
    if (sink->characters_that_would_be_written + 1 < sink->capacity_including_terminator) {
        sink->buffer[sink->characters_that_would_be_written] = character;
    }
    sink->characters_that_would_be_written++;
}

static void put_repeated_character_into_sink(output_sink_t *sink, char character, int repeat_count) {
    while (repeat_count-- > 0) put_character_into_sink(sink, character);
}

static int read_decimal_number_or_star(const char **format_cursor, va_list *arguments, bool *is_negative_star) {
    int value = 0;
    *is_negative_star = false;
    if (**format_cursor == '*') {
        ++*format_cursor;
        value = va_arg(*arguments, int);
        if (value < 0) {
            *is_negative_star = true;
            value = -value;
        }
        return value;
    }
    while (**format_cursor >= '0' && **format_cursor <= '9') {
        value = value * 10 + (**format_cursor - '0');
        ++*format_cursor;
    }
    return value;
}

static void format_one_integer_into_sink(output_sink_t *sink, unsigned long magnitude, bool is_negative,
                                         bool is_signed, bool plus_flag, bool space_flag, bool left_flag,
                                         bool zero_flag, int width, int precision) {
    char digits[20];
    int digit_count = 0;
    do {
        digits[digit_count++] = (char)('0' + (magnitude % 10));
        magnitude /= 10;
    } while (magnitude);
    char sign_character = 0;
    if (is_signed && is_negative) sign_character = '-';
    else if (is_signed && plus_flag) sign_character = '+';
    else if (is_signed && space_flag) sign_character = ' ';
    int zero_padding = precision > digit_count ? precision - digit_count : 0;
    int body_length = digit_count + zero_padding + (sign_character ? 1 : 0);
    int space_padding = width > body_length ? width - body_length : 0;
    if (zero_flag && !left_flag && precision < 0) {
        zero_padding += space_padding;
        space_padding = 0;
    }
    if (!left_flag) put_repeated_character_into_sink(sink, ' ', space_padding);
    if (sign_character) put_character_into_sink(sink, sign_character);
    put_repeated_character_into_sink(sink, '0', zero_padding);
    while (digit_count) put_character_into_sink(sink, digits[--digit_count]);
    if (left_flag) put_repeated_character_into_sink(sink, ' ', space_padding);
}

int vsnprintf(char *buffer, size_t count, const char *format, va_list arguments) {
    output_sink_t sink = {buffer, count, 0};
    va_list argument_cursor;
    va_copy(argument_cursor, arguments);
    for (const char *cursor = format; *cursor; ++cursor) {
        if (*cursor != '%') {
            put_character_into_sink(&sink, *cursor);
            continue;
        }
        const char *specification_start = cursor++;
        bool plus_flag = false, space_flag = false, left_flag = false, zero_flag = false;
        for (;; ++cursor) {
            if (*cursor == '+') plus_flag = true;
            else if (*cursor == ' ') space_flag = true;
            else if (*cursor == '-') left_flag = true;
            else if (*cursor == '0') zero_flag = true;
            else break;
        }
        bool star_was_negative;
        int width = read_decimal_number_or_star(&cursor, &argument_cursor, &star_was_negative);
        if (star_was_negative) left_flag = true;
        int precision = -1;
        if (*cursor == '.') {
            ++cursor;
            precision = read_decimal_number_or_star(&cursor, &argument_cursor, &star_was_negative);
            if (star_was_negative) precision = -1;
        }
        bool is_long = false;
        if (*cursor == 'l') {
            is_long = true;
            ++cursor;
        }
        char conversion = *cursor;
        if (conversion == 'd' || conversion == 'i' || conversion == 'u') {
            bool is_signed = conversion != 'u';
            long signed_value = 0;
            unsigned long unsigned_value = 0;
            if (is_signed) signed_value = is_long ? va_arg(argument_cursor, long) : (long)va_arg(argument_cursor, int);
            else unsigned_value = is_long ? va_arg(argument_cursor, unsigned long) : (unsigned long)va_arg(argument_cursor, unsigned int);
            bool is_negative = is_signed && signed_value < 0;
            unsigned long magnitude = is_signed ? (is_negative ? 0UL - (unsigned long)signed_value : (unsigned long)signed_value)
                                                : unsigned_value;
            format_one_integer_into_sink(&sink, magnitude, is_negative, is_signed, plus_flag, space_flag,
                                         left_flag, zero_flag, width, precision);
        } else if (conversion == 'c') {
            int space_padding = width > 1 ? width - 1 : 0;
            if (!left_flag) put_repeated_character_into_sink(&sink, ' ', space_padding);
            put_character_into_sink(&sink, (char)va_arg(argument_cursor, int));
            if (left_flag) put_repeated_character_into_sink(&sink, ' ', space_padding);
        } else if (conversion == 's') {
            const char *text = va_arg(argument_cursor, const char *);
            int length = 0;
            while (text[length] && (precision < 0 || length < precision)) ++length;
            int space_padding = width > length ? width - length : 0;
            if (!left_flag) put_repeated_character_into_sink(&sink, ' ', space_padding);
            for (int index = 0; index < length; ++index) put_character_into_sink(&sink, text[index]);
            if (left_flag) put_repeated_character_into_sink(&sink, ' ', space_padding);
        } else if (conversion == '%') {
            put_character_into_sink(&sink, '%');
        } else {
            for (const char *literal = specification_start; literal <= cursor && *literal; ++literal) {
                put_character_into_sink(&sink, *literal);
            }
            if (!conversion) break;
        }
    }
    va_end(argument_cursor);
    if (count) sink.buffer[sink.characters_that_would_be_written < count ? sink.characters_that_would_be_written : count - 1] = '\0';
    return (int)sink.characters_that_would_be_written;
}

int snprintf(char *buffer, size_t count, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    int length = vsnprintf(buffer, count, format, arguments);
    va_end(arguments);
    return length;
}
