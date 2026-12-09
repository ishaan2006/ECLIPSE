/* calc/infer_stage3_chat/src/stage3_model.c
   Portable integer core for the frozen Stage 3 chat model.
   Bit-exact match to reference/stage3_integer_model.py. */

#include "stage3_model.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static void fmt_mlp_name(char *buf, uint16_t layer_idx, const char *mid, int expert) {
    /* Avoid snprintf (__ldivu in _vsnprintf was ~7% of total eZ80 runtime). */
    char *p = buf;
    memcpy(p, "mlps.", 5);
    p += 5;
    *p++ = (char)('0' + (layer_idx % 10u));
    *p++ = '.';
    while (*mid) *p++ = *mid++;
    if (expert >= 0) {
        *p++ = '.';
        *p++ = (char)('0' + (expert % 10));
    }
    *p = '\0';
}

static void fmt_mixer_name(char *buf, uint16_t layer_idx, const char *suffix) {
    char *p = buf;
    memcpy(p, "sequence_mixers.", 16);
    p += 16;
    *p++ = (char)('0' + (layer_idx % 10u));
    *p++ = '.';
    while (*suffix) *p++ = *suffix++;
    *p = '\0';
}

/* Large per-step scratch buffers live in static RAM, not on the stack.
   The TI-84 Plus CE C stack is only ~4 KB (0xD1987E..0xD1A87E) and the OS/shell
   already uses part of it before main(). Keeping these as locals gave
   execute_step_internal a 3,064-byte frame; with main -> run_generation_turn ->
   stage3_model_step -> weight reader on top, the first generation step overflowed
   the stack into OS RAM and the calculator reset ("RAM Cleared"). The model is
   single-threaded and never re-enters a step (context-wrap replay is sequential),
   so sharing these buffers is safe. */
static int8_t  s_row_codes[STAGE3_MODEL_WIDTH];
static int16_t s_hidden_pre[STAGE3_MODEL_WIDTH];
static int16_t s_positive[STAGE3_MODEL_WIDTH];
static int8_t  s_emb_codes[STAGE3_MODEL_WIDTH];
static int16_t s_residual[STAGE3_MODEL_WIDTH];
static int16_t s_gate_logits[STAGE3_MODEL_WIDTH];
static int16_t s_cand_logits[STAGE3_MODEL_WIDTH];
static int32_t s_scores[STAGE3_MODEL_CONTEXT];
static uint8_t s_weights[STAGE3_MODEL_CONTEXT];
static int16_t s_projected[STAGE3_MODEL_WIDTH];
static int16_t s_z[STAGE3_MODEL_WIDTH];
static uint16_t s_retained[STAGE3_MODEL_CONTEXT - 1];
static Stage3XPrep s_xprep;

static inline int16_t clip16(int32_t val) {
    if (val < -32768) return -32768;
    if (val > 32767) return 32767;
    return (int16_t)val;
}

static inline int8_t clip8(int32_t val) {
    if (val < -128) return -128;
    if (val > 127) return 127;
    return (int8_t)val;
}

static inline int32_t div_round(int64_t num, int64_t den) {
    if (den <= 0) return 0;
    if (num < 0) {
        return (int32_t)(-((-num + (den >> 1)) / den));
    } else {
        return (int32_t)((num + (den >> 1)) / den);
    }
}

static inline int32_t requant(int64_t num, int shift) {
    if (shift <= 0) return (int32_t)(num << (-shift));
    int64_t half = (int64_t)1 << (shift - 1);
    if (num < 0) {
        return (int32_t)(-((-num + half) >> shift));
    } else {
        return (int32_t)((num + half) >> shift);
    }
}

/* Fast paths in native 24-bit int / 32-bit long arithmetic. The eZ80 has no
   64-bit hardware support: every int64 multiply is a ~8,700-cycle library call
   (__llmulu), which was 71% of all time per token. Each helper below documents
   why its operands fit, so results stay bit-identical to the int64 versions. */
static inline int32_t requant32(int32_t num, int shift) {
    if (shift <= 0) return num << (-shift);
    int32_t half = (int32_t)1 << (shift - 1);
    if (num < 0) return -((-num + half) >> shift);
    return (num + half) >> shift;
}

#ifdef __ez80__
int s3_dot_u8_i8_64(const uint8_t *a_u8, const int8_t *b_i8, unsigned int *sum_b_out);
#endif

/* Bit-exact div_round_int(num, 255) for |num| <= 32640 without division. */
static inline int div_round_255_exact(int num) {
    if (num < 0) {
        int a = -num + 128;
        return -((a + (a >> 8)) >> 8);
    }
    int a = num + 128;
    return (a + (a >> 8)) >> 8;
}

static uint32_t isqrt64(uint64_t n) {
    if (n == 0) return 0;
    uint64_t x0 = n >> 1;
    if (x0 == 0) return 1;
    uint64_t x1 = (x0 + n / x0) >> 1;
    while (x1 < x0) {
        x0 = x1;
        x1 = (x0 + n / x0) >> 1;
    }
    return (uint32_t)x0;
}

int stage3_model_init(const Stage3ModelIO *io, Stage3ModelState *state) {
    if (!io || !state || !io->read_weight_row || !io->read_embedding_row ||
        !io->final_norm_q12 || !io->sigmoid_u8 || !io->exp_u8) {
        return STAGE3_MODEL_BAD_ARGUMENT;
    }
    stage3_model_reset(io, state);

    for (int i = -128; i < 128; ++i) {
        int idx = i * 2;
        if (idx < -128) idx = -128;
        if (idx > 127) idx = 127;
        uint8_t sig = io->sigmoid_u8[idx + 128];
        int32_t val = (2 * (int32_t)sig - 255) * 127;
        int32_t rounded = div_round(val, 255);
        state->tanh_q7[i + 128] = clip8(rounded);
    }
    state->initialized = 1;
    return STAGE3_MODEL_OK;
}

void stage3_model_reset(const Stage3ModelIO *io, Stage3ModelState *state) {
    (void)io;
    if (!state) return;
    memset(state->gru_state, 0, sizeof(state->gru_state));
    memset(state->key_cache, 0, sizeof(state->key_cache));
    memset(state->value_cache, 0, sizeof(state->value_cache));
    memset(state->seen_tokens, 0, sizeof(state->seen_tokens));
    state->history_length = 0;
}

static int linear_dense(const Stage3ModelIO *io, const char *matrix_name,
                        const int16_t *x, uint16_t cols, uint16_t rows,
                        int input_frac, int output_frac, int16_t *out) {
    int8_t *row_codes = s_row_codes;
    uint8_t shift = 0;

    if ((io->dot_matrix || io->dot_row) && (cols & 31u) == 0) {
        Stage3XPrep *xp = &s_xprep;
        uint32_t sl = 0, sh = 0;
        for (uint16_t c = 0; c < cols; ++c) {
            uint16_t v = (uint16_t)x[c];
            uint8_t lo = (uint8_t)v;
            uint8_t hi = (uint8_t)((uint8_t)(v >> 8) ^ 0x80u); /* (int8)hi + 128 */
            xp->xl[c] = lo;
            xp->xh[c] = hi;
            xp->xhl[2u * c] = hi;
            xp->xhl[2u * c + 1u] = lo;
            sl += lo;
            sh += hi;
        }
        xp->sum_xl = sl;
        xp->sum_xh = sh;
        if (io->dot_matrix) {
            return io->dot_matrix(io->context, matrix_name, rows, cols, xp,
                                  input_frac - output_frac, out);
        }
        for (uint16_t r = 0; r < rows; ++r) {
            int32_t acc;
            if (io->dot_row(io->context, matrix_name, r, cols, xp, &acc, &shift) != 0) {
                return STAGE3_MODEL_PARAMETER_READ_FAILED;
            }
            int d = (int)shift + input_frac - output_frac;
            int32_t scaled = (d >= 0) ? requant32(acc, d) : (int32_t)((int64_t)acc << (-d));
            out[r] = clip16(scaled);
        }
        return STAGE3_MODEL_OK;
    }

    for (uint16_t r = 0; r < rows; ++r) {
        if (io->read_weight_row(io->context, matrix_name, r, cols, row_codes, &shift) != 0) {
            return STAGE3_MODEL_PARAMETER_READ_FAILED;
        }
        /* |code| <= 128, |x| <= 32768: each product < 2^22 fits a 24-bit int;
           256 of them sum to < 2^30, which fits int32. */
        int32_t acc = 0;
        for (uint16_t c = 0; c < cols; ++c) {
            acc += (int)row_codes[c] * (int)x[c];
        }
        int d = (int)shift + input_frac - output_frac;
        int32_t scaled = (d >= 0) ? requant32(acc, d) : (int32_t)((int64_t)acc << (-d));
        out[r] = clip16(scaled);
    }
    return STAGE3_MODEL_OK;
}

static void select_top32_stable(const int16_t *positive, uint16_t *selected_indices) {
    /* Stable selection of top STAGE3_MOE_TOP_K values (ties -> lowest idx). */
    selected_indices[0] = 0;
    for (uint16_t i = 1; i < STAGE3_MOE_TOP_K; ++i) {
        int16_t val = positive[i];
        int j = (int)i - 1;
        while (j >= 0 && positive[selected_indices[j]] < val) {
            selected_indices[j + 1] = selected_indices[j];
            --j;
        }
        selected_indices[j + 1] = i;
    }
    for (uint16_t i = STAGE3_MOE_TOP_K; i < STAGE3_MODEL_WIDTH; ++i) {
        int16_t val = positive[i];
        if (val <= positive[selected_indices[STAGE3_MOE_TOP_K - 1u]]) continue;
        int j = (int)STAGE3_MOE_TOP_K - 2;
        while (j >= 0 && positive[selected_indices[j]] < val) {
            selected_indices[j + 1] = selected_indices[j];
            --j;
        }
        selected_indices[j + 1] = i;
    }
}

static int execute_mlp(const Stage3ModelIO *io, uint16_t layer_idx,
                       int16_t *residual) {
    char name_buf[48];
    int16_t router_logits[4];

    fmt_mlp_name(name_buf, layer_idx, "router", -1);
    int rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, 4, 7, 7, router_logits);
    if (rc != 0) return rc;

    /* Stable tie to lowest expert */
    uint8_t expert = 0;
    int16_t max_val = router_logits[0];
    for (uint8_t e = 1; e < 4; ++e) {
        if (router_logits[e] > max_val) {
            max_val = router_logits[e];
            expert = e;
        }
    }

    int16_t *hidden_pre = s_hidden_pre;
    fmt_mlp_name(name_buf, layer_idx, "up", expert);
    rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, STAGE3_MODEL_WIDTH, 7, 7, hidden_pre);
    if (rc != 0) return rc;

    int16_t *positive = s_positive;
    for (uint16_t i = 0; i < STAGE3_MODEL_WIDTH; ++i) {
        positive[i] = (hidden_pre[i] > 0) ? hidden_pre[i] : 0;
    }

    static uint16_t selected[STAGE3_MOE_TOP_K];
    select_top32_stable(positive, selected);

    /* Compute sparse hidden activations: exactly STAGE3_MOE_TOP_K non-zeros */
    static int16_t hidden_sparse[STAGE3_MOE_TOP_K];
    for (uint16_t k = 0; k < STAGE3_MOE_TOP_K; ++k) {
        uint16_t idx = selected[k];
        uint32_t sq = (uint32_t)positive[idx] * (uint32_t)positive[idx];
        int32_t req = requant32((int32_t)sq, 8); /* sq <= 32767^2 < 2^31 */
        hidden_sparse[k] = (req > 255) ? 255 : (int16_t)req;
    }

    /* Down projection: matrix is down.expert (256 rows, 256 cols).
       Only the 32 selected columns have non-zero hidden activation. */
    fmt_mlp_name(name_buf, layer_idx, "down", expert);
    int8_t *row_codes = s_row_codes;
    uint8_t shift = 0;

    if (io->sparse_dot_matrix || io->sparse_dot_row) {
        static Stage3SparsePrep sp;
        uint16_t sh = 0;
        for (uint16_t k = 0; k < STAGE3_MOE_TOP_K; ++k) {
            uint16_t c = selected[k];
            sp.byte_off[k] = (uint8_t)(c >> 1);
            sp.is_hi[k] = (uint8_t)(c & 1u);
            sp.grp_off[k] = (uint8_t)(c >> 5);
            sp.h_u8[k] = (uint8_t)hidden_sparse[k];
            sh += sp.h_u8[k];
        }
        sp.sum_h = sh;
        if (io->sparse_dot_matrix) {
            return io->sparse_dot_matrix(io->context, name_buf, STAGE3_MODEL_WIDTH,
                                         STAGE3_MODEL_WIDTH, &sp, residual);
        }
        for (uint16_t r = 0; r < STAGE3_MODEL_WIDTH; ++r) {
            int32_t acc = 0;
            if (io->sparse_dot_row(io->context, name_buf, r, STAGE3_MODEL_WIDTH, &sp, &acc, &shift) != 0) {
                return STAGE3_MODEL_PARAMETER_READ_FAILED;
            }
            int d = (int)shift + 6 - 7;
            int32_t delta = (d >= 0) ? requant32(acc, d) : (int32_t)acc << (-d);
            residual[r] = clip16((int32_t)residual[r] + delta);
        }
        return STAGE3_MODEL_OK;
    }

    for (uint16_t r = 0; r < STAGE3_MODEL_WIDTH; ++r) {
        int acc = 0;
        if (io->read_weight_cols) {
            /* Only the STAGE3_MOE_TOP_K selected columns are needed: skip decoding the rest. */
            int8_t codes_k[STAGE3_MOE_TOP_K];
            if (io->read_weight_cols(io->context, name_buf, r, STAGE3_MODEL_WIDTH, selected, STAGE3_MOE_TOP_K, codes_k, &shift) != 0) {
                return STAGE3_MODEL_PARAMETER_READ_FAILED;
            }
            for (uint16_t k = 0; k < STAGE3_MOE_TOP_K; ++k) {
                acc += (int)codes_k[k] * (int)hidden_sparse[k];
            }
        } else {
            if (io->read_weight_row(io->context, name_buf, r, STAGE3_MODEL_WIDTH, row_codes, &shift) != 0) {
                return STAGE3_MODEL_PARAMETER_READ_FAILED;
            }
            for (uint16_t k = 0; k < STAGE3_MOE_TOP_K; ++k) {
                acc += (int)row_codes[selected[k]] * (int)hidden_sparse[k];
            }
        }
        int d = (int)shift + 6 - 7;
        int32_t delta = (d >= 0) ? requant32(acc, d) : (int32_t)acc << (-d);
        residual[r] = clip16((int32_t)residual[r] + delta);
    }
    return STAGE3_MODEL_OK;
}

static int execute_step_internal(const Stage3ModelIO *io, Stage3ModelState *state,
                                uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB],
                                bool compute_logits,
                                const uint16_t *allowed_tokens, uint16_t allowed_count) {
    if (token_id >= STAGE3_MODEL_VOCAB) return STAGE3_MODEL_BAD_ARGUMENT;

    int8_t *emb_codes = s_emb_codes;
    uint16_t emb_scale = 0;
    if (io->read_embedding_row(io->context, token_id, emb_codes, &emb_scale) != 0) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }

    int16_t *residual = s_residual;
    for (uint16_t i = 0; i < STAGE3_MODEL_WIDTH; ++i) {
        int32_t prod = (int32_t)emb_codes[i] * (int32_t)emb_scale;
        residual[i] = clip16(requant(prod, 9));
    }

    uint16_t gru_idx = 0;
    uint16_t attn_idx = 0;
    char name_buf[48];

    for (uint16_t layer = 0; layer < STAGE3_MODEL_LAYERS; ++layer) {
        if ((layer & 1u) == 0u) {
            /* minGRU layer (layers 0, 2) */
            int16_t *gate_logits = s_gate_logits;
            int16_t *cand_logits = s_cand_logits;

            fmt_mixer_name(name_buf, layer, "gate_proj");
            int rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, STAGE3_MODEL_WIDTH, 7, 7, gate_logits);
            if (rc != 0) return rc;

            fmt_mixer_name(name_buf, layer, "cand_proj");
            rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, STAGE3_MODEL_WIDTH, 7, 7, cand_logits);
            if (rc != 0) return rc;

            int8_t *st = state->gru_state[gru_idx++];
            for (uint16_t j = 0; j < STAGE3_MODEL_WIDTH; ++j) {
                int32_t g_idx = clip8(requant32(gate_logits[j], 3));
                uint8_t gate = io->sigmoid_u8[g_idx + 128];

                int32_t c_idx = clip8(requant32(cand_logits[j], 3));
                int8_t cand = state->tanh_q7[c_idx + 128];

                /* |num| <= 255 * 128 < 2^16 and |out_num| <= 128 * 128: exact without division. */
                int s_prev = (int)st[j];
                int num = (int)gate * ((int)cand - s_prev) + (s_prev << 8) - s_prev;
                int8_t s_new = clip8(div_round_255_exact(num));
                st[j] = s_new;

                int delta = (int)s_new + (s_new >= 64 ? 1 : (s_new <= -64 ? -1 : 0));
                residual[j] = clip16((int32_t)residual[j] + delta);
            }
        } else {
            /* Linear Attention layer (layers 1, 3) */
            static int16_t q_raw[STAGE3_MODEL_KV_WIDTH];
            static int16_t k_raw[STAGE3_MODEL_KV_WIDTH];
            static int16_t v_raw[STAGE3_MODEL_KV_WIDTH];
            uint16_t a_slot = attn_idx++;

            fmt_mixer_name(name_buf, layer, "q_proj");
            int rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, STAGE3_MODEL_KV_WIDTH, 7, 7, q_raw);
            if (rc != 0) return rc;
            fmt_mixer_name(name_buf, layer, "k_proj");
            rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, STAGE3_MODEL_KV_WIDTH, 7, 7, k_raw);
            if (rc != 0) return rc;
            fmt_mixer_name(name_buf, layer, "v_proj");
            rc = linear_dense(io, name_buf, residual, STAGE3_MODEL_WIDTH, STAGE3_MODEL_KV_WIDTH, 7, 7, v_raw);
            if (rc != 0) return rc;

            uint16_t pos = state->history_length;
            int8_t *k_slot = state->key_cache[a_slot][pos];
            int8_t *v_slot = state->value_cache[a_slot][pos];

            int8_t q_vec[STAGE3_MODEL_KV_WIDTH];
            for (uint16_t j = 0; j < STAGE3_MODEL_KV_WIDTH; ++j) {
                q_vec[j] = clip8(requant32(q_raw[j], 1));
                k_slot[j] = clip8(requant32(k_raw[j], 1));
                v_slot[j] = clip8(requant32(v_raw[j], 1));
            }

            int32_t *scores = s_scores;
            int32_t max_score = -2147483647L;
#ifdef __ez80__
            uint8_t q_u8[STAGE3_MODEL_KV_WIDTH];
            unsigned int sum_q = 0;
            for (uint16_t j = 0; j < STAGE3_MODEL_KV_WIDTH; ++j) {
                uint8_t u = (uint8_t)((uint8_t)q_vec[j] ^ 0x80u);
                q_u8[j] = u;
                sum_q += u;
            }
            for (uint16_t p = 0; p <= pos; ++p) {
                unsigned int sum_k = 0;
                int P = s3_dot_u8_i8_64(q_u8, state->key_cache[a_slot][p], &sum_k);
                int dot = P - 128 * (int)sum_q - 128 * (int)sum_k + 16384 * (int)STAGE3_MODEL_KV_WIDTH;
                scores[p] = requant32(dot, 11);
                if (scores[p] > max_score) max_score = scores[p];
            }
#else
            for (uint16_t p = 0; p <= pos; ++p) {
                /* 64 products of int8 x int8: |dot| <= 2^20 fits a 24-bit int. */
                int dot = 0;
                const int8_t *kr = state->key_cache[a_slot][p];
                for (uint16_t j = 0; j < STAGE3_MODEL_KV_WIDTH; ++j) {
                    dot += (int)q_vec[j] * (int)kr[j];
                }
                scores[p] = requant32(dot, 11);
                if (scores[p] > max_score) max_score = scores[p];
            }
#endif

            uint32_t den = 0;
            uint8_t *weights = s_weights;
            for (uint16_t p = 0; p <= pos; ++p) {
                int32_t diff = scores[p] - max_score;
                if (diff < -128) diff = -128;
                if (diff > 0) diff = 0;
                weights[p] = io->exp_u8[diff + 128];
                den += weights[p];
            }

            static int32_t v_acc[STAGE3_MODEL_KV_WIDTH];
            memset(v_acc, 0, sizeof(v_acc));
            for (uint16_t p = 0; p <= pos; ++p) {
                int w = (int)weights[p];
                if (w == 0) continue;
                const int8_t *vr = state->value_cache[a_slot][p];
                for (uint16_t col = 0; col < STAGE3_MODEL_KV_WIDTH; ++col) {
                    v_acc[col] += w * (int)vr[col];
                }
            }
            static int16_t att[STAGE3_MODEL_KV_WIDTH];
            for (uint16_t col = 0; col < STAGE3_MODEL_KV_WIDTH; ++col) {
                att[col] = clip8(div_round(v_acc[col], den));
            }

            int16_t *projected = s_projected;
            fmt_mixer_name(name_buf, layer, "o_proj");
            rc = linear_dense(io, name_buf, att, STAGE3_MODEL_KV_WIDTH, STAGE3_MODEL_WIDTH, 6, 7, projected);
            if (rc != 0) return rc;

            for (uint16_t j = 0; j < STAGE3_MODEL_WIDTH; ++j) {
                residual[j] = clip16((int32_t)residual[j] + (int32_t)projected[j]);
            }
        }

        int rc = execute_mlp(io, layer, residual);
        if (rc != 0) return rc;
    }

    /* Record token in history and seen_tokens */
    state->token_history[state->history_length++] = token_id;
    state->seen_tokens[token_id / 8] |= (uint8_t)(1u << (token_id % 8));

    if (!compute_logits) return STAGE3_MODEL_OK;

    /* Final RMSNorm */
    uint64_t sum_sq = 0;
    for (uint16_t j = 0; j < STAGE3_MODEL_WIDTH; ++j) {
        sum_sq += (uint64_t)((int32_t)residual[j] * (int32_t)residual[j]);
    }
    uint32_t denom = isqrt64(((sum_sq << 24) / STAGE3_MODEL_WIDTH) + 32768u);
    if (denom < 1) denom = 1;

    int16_t *z = s_z;
    for (uint16_t j = 0; j < STAGE3_MODEL_WIDTH; ++j) {
        int64_t num = (int64_t)residual[j] * 128LL * (int64_t)io->final_norm_q12[j];
        z[j] = clip16(div_round(num, denom));
    }

    /* Output Heads */
    static int16_t class_logits[32];
    int rc = linear_dense(io, "class_head", z, STAGE3_MODEL_WIDTH, 32, 7, 7, class_logits);
    if (rc != 0) return rc;

    /* Copy Gate */
    int16_t copy_logit = 0;
    rc = linear_dense(io, "copy_gate", z, STAGE3_MODEL_WIDTH, 1, 7, 7, &copy_logit);
    if (rc != 0) return rc;

    int32_t c_idx = clip8(requant32(copy_logit, 3));
    uint8_t copy_gate = io->sigmoid_u8[c_idx + 128];
    int32_t boost = div_round((int32_t)copy_gate * 192, 255);

    if (allowed_tokens && allowed_count > 0) {
        for (uint16_t tok = 0; tok < STAGE3_MODEL_VOCAB; ++tok) {
            logits_out[tok] = -2147483647L;
        }
        Stage3XPrep *xp = &s_xprep;
        uint32_t sl = 0, sh = 0;
        for (uint16_t c = 0; c < STAGE3_MODEL_WIDTH; ++c) {
            uint16_t v = (uint16_t)z[c];
            uint8_t lo = (uint8_t)v;
            uint8_t hi = (uint8_t)((uint8_t)(v >> 8) ^ 0x80u);
            xp->xl[c] = lo;
            xp->xh[c] = hi;
            xp->xhl[2u * c] = hi;
            xp->xhl[2u * c + 1u] = lo;
            sl += lo;
            sh += hi;
        }
        xp->sum_xl = sl;
        xp->sum_xh = sh;
        for (uint16_t k = 0; k < allowed_count; ++k) {
            uint16_t tok = allowed_tokens[k];
            if (tok >= STAGE3_MODEL_VOCAB) continue;
            int32_t acc = 0;
            uint8_t shift = 0;
            if (io->dot_row) {
                if (io->dot_row(io->context, "token_head", tok, STAGE3_MODEL_WIDTH, xp, &acc, &shift) != 0) {
                    return STAGE3_MODEL_PARAMETER_READ_FAILED;
                }
            } else {
                int8_t *row_codes = s_row_codes;
                if (io->read_weight_row(io->context, "token_head", tok, STAGE3_MODEL_WIDTH, row_codes, &shift) != 0) {
                    return STAGE3_MODEL_PARAMETER_READ_FAILED;
                }
                for (uint16_t c = 0; c < STAGE3_MODEL_WIDTH; ++c) {
                    acc += (int)row_codes[c] * (int)z[c];
                }
            }
            int16_t tok_logit = clip16(requant32(acc, (int)shift));
            int32_t res = (int32_t)class_logits[tok / 32] + (int32_t)tok_logit;
            if (state->seen_tokens[tok / 8] & (uint8_t)(1u << (tok % 8))) {
                res += boost;
            }
            logits_out[tok] = res;
        }
        return STAGE3_MODEL_OK;
    }

    static int16_t s_token_logits[STAGE3_MODEL_VOCAB];
    rc = linear_dense(io, "token_head", z, STAGE3_MODEL_WIDTH, STAGE3_MODEL_VOCAB, 7, 7, s_token_logits);
    if (rc != 0) return rc;

    for (uint16_t tok = 0; tok < STAGE3_MODEL_VOCAB; ++tok) {
        int32_t res = (int32_t)class_logits[tok / 32] + (int32_t)s_token_logits[tok];
        if (state->seen_tokens[tok / 8] & (uint8_t)(1u << (tok % 8))) {
            res += boost;
        }
        logits_out[tok] = res;
    }

    return STAGE3_MODEL_OK;
}

static int model_advance(const Stage3ModelIO *io, Stage3ModelState *state,
                         uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB],
                         bool compute_logits,
                         const uint16_t *allowed_tokens, uint16_t allowed_count);

int stage3_model_feed(const Stage3ModelIO *io, Stage3ModelState *state,
                      uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB]) {
    return model_advance(io, state, token_id, logits_out, false, NULL, 0);
}

int stage3_model_step(const Stage3ModelIO *io, Stage3ModelState *state,
                      uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB]) {
    return model_advance(io, state, token_id, logits_out, true, NULL, 0);
}

int stage3_model_step_subset(const Stage3ModelIO *io, Stage3ModelState *state,
                             uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB],
                             const uint16_t *allowed_tokens, uint16_t allowed_count) {
    return model_advance(io, state, token_id, logits_out, true, allowed_tokens, allowed_count);
}

static int model_advance(const Stage3ModelIO *io, Stage3ModelState *state,
                         uint16_t token_id, int32_t logits_out[STAGE3_MODEL_VOCAB],
                         bool compute_logits,
                         const uint16_t *allowed_tokens, uint16_t allowed_count) {
    if (!io || !state || !logits_out || !state->initialized) {
        return STAGE3_MODEL_BAD_ARGUMENT;
    }
    if (state->history_length >= STAGE3_MODEL_CONTEXT) {
        /* Context wrap: retain 127 prior tokens, replay them, then process new token */
        uint16_t *retained = s_retained;
        memcpy(retained, state->token_history + 1, (STAGE3_MODEL_CONTEXT - 1) * sizeof(uint16_t));
        stage3_model_reset(io, state);
        for (uint16_t i = 0; i < STAGE3_MODEL_CONTEXT - 1; ++i) {
            int rc = execute_step_internal(io, state, retained[i], logits_out, false, NULL, 0);
            if (rc != 0) return rc;
        }
    }
    return execute_step_internal(io, state, token_id, logits_out, compute_logits,
                                 allowed_tokens, allowed_count);
}
