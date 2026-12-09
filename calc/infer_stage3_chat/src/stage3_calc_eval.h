/* calc/infer_stage3_chat/src/stage3_calc_eval.h
   S3CALC evolved recursive-descent signed-24-bit integer evaluator. */
#ifndef STAGE3_CALC_EVAL_H
#define STAGE3_CALC_EVAL_H

#include <stdbool.h>
#include <stdint.h>

bool stage3_eval_calc_expression(const char *expr, int32_t *result_out);
bool stage3_eval_calc_text(const char *expr, char *out, uint8_t max_out);

#endif /* STAGE3_CALC_EVAL_H */
