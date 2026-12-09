/* Portable integer core for the frozen Stage 3 chat model.

Parameter-reader ABI for the archive loader:
  - read_weight_row returns one row of signed INT8 codes in output-major order,
    plus that matrix's frozen shift (0..14). The callback may read raw INT8 or
    unpack a compressed representation into `codes`.
  - read_embedding_row returns INT8 codes and the row's uint16 Q16 scale.
  - final_norm_q12 and the 256-entry Q4/Q8 sigmoid and exp tables are supplied
    as immutable metadata pointers.

Matrix names are the exporter names, e.g. "sequence_mixers.0.gate_proj",
"mlps.2.up.1", "class_head", and "copy_gate". All mutable inference state is
caller-owned; the core has no TI-OS or archive dependencies.
*/
#ifndef STAGE3_MODEL_H
#define STAGE3_MODEL_H

#include <stdint.h>

#define STAGE3_MODEL_WIDTH 160u
#define STAGE3_MODEL_VOCAB 1024u
#define STAGE3_MODEL_CONTEXT 96u
#define STAGE3_MODEL_KV_WIDTH 64u
#define STAGE3_MODEL_GRU_COUNT 2u
#define STAGE3_MODEL_LAYERS 4u
#define STAGE3_MODEL_ATTN_COUNT 2u
#define STAGE3_MOE_TOP_K 16u

typedef int (*stage3_read_weight_row_fn)(void *context, const char *matrix_name,
                                         uint16_t row, uint16_t columns,
                                         int8_t *codes_out, uint8_t *shift_out);
typedef int (*stage3_read_embedding_row_fn)(void *context, uint16_t token_id,
                                            int8_t codes_out[STAGE3_MODEL_WIDTH],
                                            uint16_t *scale_q16_out);

/* Activation vector pre-split for the fast kernel: x = 256*(xh-128) + xl. */
typedef struct {
    uint8_t xl[STAGE3_MODEL_WIDTH];  /* low byte of x, unsigned */
    uint8_t xh[STAGE3_MODEL_WIDTH];  /* high byte of x + 128 */
    uint8_t xhl[STAGE3_MODEL_WIDTH * 2]; /* interleaved (xh[c], xl[c]) for fused kernel */
    uint32_t sum_xl, sum_xh;
} Stage3XPrep;

/* Optional fast path: returns the exact int32 dot product of one weight row
   with the prepared vector (and the matrix shift). NULL = use read_weight_row. */
typedef int (*stage3_dot_row_fn)(void *context, const char *matrix_name,
                                 uint16_t row, uint16_t columns,
                                 const Stage3XPrep *xp, int32_t *acc_out,
                                 uint8_t *shift_out);

/* Optional: read only selected columns of one weight row (codes_out[k] =
   W[row][idx[k]]). Used by the sparse MoE down projection. */
typedef int (*stage3_read_weight_cols_fn)(void *context, const char *matrix_name,
                                          uint16_t row, uint16_t columns,
                                          const uint16_t *idx, uint8_t count,
                                          int8_t *codes_out, uint8_t *shift_out);

/* Precomputed sparse-column descriptors + uint8 activations for MoE down_proj. */
typedef struct {
    uint8_t byte_off[STAGE3_MOE_TOP_K];
    uint8_t is_hi[STAGE3_MOE_TOP_K];
    uint8_t grp_off[STAGE3_MOE_TOP_K];
    uint8_t h_u8[STAGE3_MOE_TOP_K];
    uint16_t sum_h;
} Stage3SparsePrep;

/* Optional: compute exact int32 dot product of 32 selected columns of one row. */
typedef int (*stage3_sparse_dot_row_fn)(void *context, const char *matrix_name,
                                        uint16_t row, uint16_t columns,
                                        const Stage3SparsePrep *sp,
                                        int32_t *acc_out, uint8_t *shift_out);

/* Optional: compute full matrix-vector product (out[r] = clip16(requant(W[r]*x)))
   in one call, avoiding per-row lookup and Flash address math. */
typedef int (*stage3_dot_matrix_fn)(void *context, const char *matrix_name,
                                    uint16_t rows, uint16_t columns,
                                    const Stage3XPrep *xp, int frac_delta,
                                    int16_t *out);

/* Optional: compute full sparse MoE down-projection and add into residual[]. */
typedef int (*stage3_sparse_dot_matrix_fn)(void *context, const char *matrix_name,
                                           uint16_t rows, uint16_t columns,
                                           const Stage3SparsePrep *sp,
                                           int16_t *residual);

typedef struct {
    void *context;
    stage3_read_weight_row_fn read_weight_row;
    stage3_read_embedding_row_fn read_embedding_row;
    const int16_t *final_norm_q12; /* 256 entries */
    const uint8_t *sigmoid_u8;     /* 256 entries, signed-Q4 input indexed +128 */
    const uint8_t *exp_u8;         /* 256 entries, signed-Q4 input indexed +128 */
    /* Optional fast paths (NULL = portable path). Kept last so existing
       initializers and the ctypes mirror in tests stay compatible. */
    stage3_dot_row_fn dot_row;
    stage3_read_weight_cols_fn read_weight_cols;
    stage3_sparse_dot_row_fn sparse_dot_row;
    stage3_dot_matrix_fn dot_matrix;
    stage3_sparse_dot_matrix_fn sparse_dot_matrix;
} Stage3ModelIO;

typedef struct {
    int8_t gru_state[STAGE3_MODEL_GRU_COUNT][STAGE3_MODEL_WIDTH];
    int8_t key_cache[STAGE3_MODEL_ATTN_COUNT][STAGE3_MODEL_CONTEXT][STAGE3_MODEL_KV_WIDTH];
    int8_t value_cache[STAGE3_MODEL_ATTN_COUNT][STAGE3_MODEL_CONTEXT][STAGE3_MODEL_KV_WIDTH];
    uint8_t seen_tokens[STAGE3_MODEL_VOCAB / 8u];
    uint16_t token_history[STAGE3_MODEL_CONTEXT];
    uint16_t history_length;
    int8_t tanh_q7[256];
    uint8_t initialized;
} Stage3ModelState;

enum {
    STAGE3_MODEL_OK = 0,
    STAGE3_MODEL_BAD_ARGUMENT = 1,
    STAGE3_MODEL_PARAMETER_READ_FAILED = 2,
    STAGE3_MODEL_BAD_SHIFT = 3,
    STAGE3_MODEL_ACCUMULATOR_OVERFLOW = 4
};

int stage3_model_init(const Stage3ModelIO *io, Stage3ModelState *state);
void stage3_model_reset(const Stage3ModelIO *io, Stage3ModelState *state);
/* Consumes one token and writes Q7 integer logits. Wrap resets recurrent/cache
   state and replays the retained 127 prior tokens before processing this token. */
int stage3_model_step(const Stage3ModelIO *io, Stage3ModelState *state,
                      uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB]);
/* Same state update as stage3_model_step but skips the output heads; use for
   prompt tokens whose logits are never read. logits_out is left unchanged. */
int stage3_model_feed(const Stage3ModelIO *io, Stage3ModelState *state,
                      uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB]);
/* Same as stage3_model_step, but only evaluates token_head for `allowed_tokens`
   (other logits are set to -2147483647). Used inside <calc> spans for speed. */
int stage3_model_step_subset(const Stage3ModelIO *io, Stage3ModelState *state,
                             uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB],
                             const uint16_t *allowed_tokens, uint16_t allowed_count);

#endif
