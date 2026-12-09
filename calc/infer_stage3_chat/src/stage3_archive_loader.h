/* calc/infer_stage3_chat/src/stage3_archive_loader.h
   Archived AppVar parameter loader for Stage 3 inference. */
#ifndef STAGE3_ARCHIVE_LOADER_H
#define STAGE3_ARCHIVE_LOADER_H

#include "stage3_model.h"
#include <stdbool.h>
#include <stdint.h>

bool stage3_archive_loader_init(Stage3ModelIO *io_out);
int stage3_read_weight_row_impl(void *context, const char *matrix_name,
                                uint16_t row, uint16_t columns,
                                int8_t *codes_out, uint8_t *shift_out);
int stage3_read_embedding_row_impl(void *context, uint16_t token_id,
                                   int8_t codes_out[STAGE3_MODEL_WIDTH],
                                   uint16_t *scale_q16_out);

#endif /* STAGE3_ARCHIVE_LOADER_H */
