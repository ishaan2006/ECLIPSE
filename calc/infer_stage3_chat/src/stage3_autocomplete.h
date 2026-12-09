/* calc/infer_stage3_chat/src/stage3_autocomplete.h
   S3AUTO softkey autocomplete engine. */
#ifndef STAGE3_AUTOCOMPLETE_H
#define STAGE3_AUTOCOMPLETE_H

#include <stdbool.h>
#include <stdint.h>

#define STAGE3_AUTOCOMPLETE_SLOTS 5
#define NO_SUGGESTION_INDEX 0xFFFFu

bool stage3_autocomplete_init(void);
void stage3_autocomplete_query(const char *prefix, const char *prev_word,
                               uint16_t out_indices[STAGE3_AUTOCOMPLETE_SLOTS]);
void stage3_autocomplete_get_word(uint16_t word_index, char *out_buf, uint8_t max_len);
void stage3_autocomplete_format_bar(const uint16_t indices[STAGE3_AUTOCOMPLETE_SLOTS], char *out_buf);

#endif /* STAGE3_AUTOCOMPLETE_H */
