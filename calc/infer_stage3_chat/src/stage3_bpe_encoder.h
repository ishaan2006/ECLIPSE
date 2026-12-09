#ifndef STAGE3_BPE_ENCODER_H
#define STAGE3_BPE_ENCODER_H

#include <stdint.h>
#include <stdbool.h>

void stage3_bpe_set_table(const volatile uint8_t *table_bytes);
uint8_t stage3_bpe_encode(const char *text, uint8_t text_len, uint16_t *tokens_out, uint8_t max_tokens);

#endif
