/* calc/infer_stage3_chat/src/stage3_archive_loader.c
   Streaming archived AppVar loader with grouped INT4 on-the-fly decompression. */

#include "stage3_archive_loader.h"
#include "stage3_weight_layout.h"
#include <string.h>

#ifdef __ez80__
#include "../../eclipse_common/eclipse_archive_payload.h"
#define HAVE_CALC_ARCHIVE 1
#endif

static const volatile uint8_t *appvar_payloads[STAGE3_WEIGHT_APPVAR_COUNT];
static int16_t cached_final_norm[STAGE3_MODEL_WIDTH];
static bool loader_ready = false;

static const uint8_t *get_packed_ptr(uint32_t offset, uint16_t length, uint8_t *scratch) {
    /* offset / 65000 without a 32-bit division: offset >> 16 is at most one
       below the true chunk index for every offset in the 2.6 MB bundle.
       Using `if` instead of `while` prevents ez80-clang from emitting __ldivu. */
    uint8_t chunk_idx = (uint8_t)(offset >> 16);
    uint32_t base = (uint32_t)chunk_idx * STAGE3_CHUNK_SIZE;
    if (offset - base >= STAGE3_CHUNK_SIZE) {
        ++chunk_idx;
        base += STAGE3_CHUNK_SIZE;
    }
    uint16_t chunk_off = (uint16_t)(offset - base);
    uint16_t avail = (uint16_t)(STAGE3_CHUNK_SIZE - chunk_off);
    if (length <= avail) {
        return (const uint8_t *)(appvar_payloads[chunk_idx] + chunk_off);
    }
    memcpy(scratch, (const void *)(appvar_payloads[chunk_idx] + chunk_off), avail);
    memcpy(scratch + avail, (const void *)(appvar_payloads[chunk_idx + 1]), length - avail);
    return scratch;
}

static void read_packed_bytes(uint32_t offset, uint16_t length, uint8_t *dst) {
    const uint8_t *src = get_packed_ptr(offset, length, dst);
    if (src != dst) {
        memcpy(dst, src, length);
    }
}

/* Decode table for one step value: all 16 nibble codes -> clipped int8 weight.
   |code * step| <= 8 * 255, so 24-bit int math is exact. Rebuilt only when the
   step changes (consecutive groups often share a step). */
static int8_t nib_lut[16];
static int nib_lut_step = -1;

static void build_nib_lut(uint8_t step) {
    for (int c = 0; c < 16; ++c) {
        int code = c >= 8 ? c - 16 : c;
        int w = code * (int)step;
        if (w < -127) w = -127;
        if (w > 127) w = 127;
        nib_lut[c] = (int8_t)w;
    }
    nib_lut_step = step;
}

static inline void decode_group_32(const uint8_t *nibble_bytes, uint8_t step, int8_t *out) {
    if (step != nib_lut_step) build_nib_lut(step);
    for (int i = 0; i < 16; ++i) {
        uint8_t byte = nibble_bytes[i];
        out[2 * i] = nib_lut[byte & 0x0Fu];
        out[2 * i + 1] = nib_lut[byte >> 4];
    }
}

/* Matrix-record lookup cache: the model asks for one matrix row by row, so
   remember the last record instead of scanning 73 names with strcmp per row. */
static const Stage3MatrixRecord *cached_rec = NULL;
static char cached_name[48];

static const Stage3MatrixRecord *find_record_cached(const char *name) {
    if (cached_rec && strcmp(cached_name, name) == 0) return cached_rec;
    const Stage3MatrixRecord *r = stage3_find_matrix_record(name);
    if (r) {
        strncpy(cached_name, name, sizeof(cached_name) - 1);
        cached_name[sizeof(cached_name) - 1] = 0;
        cached_rec = r;
    }
    return r;
}

int stage3_read_weight_row_impl(void *context, const char *matrix_name,
                                uint16_t row, uint16_t columns,
                                int8_t *codes_out, uint8_t *shift_out) {
    (void)context;
    const Stage3MatrixRecord *rec = find_record_cached(matrix_name);
    if (!rec || row >= rec->rows || columns != rec->cols) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }

    if (rec->is_grouped) {
        uint16_t nibble_bytes = rec->cols / 2;
        uint16_t step_bytes = rec->cols / 32;
        uint32_t total_nibbles = ((uint32_t)rec->rows * (uint32_t)rec->cols) / 2;
        uint32_t nibble_off = rec->offset + (uint32_t)row * nibble_bytes;
        uint32_t step_off = rec->offset + total_nibbles + (uint32_t)row * step_bytes;

        uint8_t nibbles[STAGE3_MODEL_WIDTH / 2];
        uint8_t steps[STAGE3_MODEL_WIDTH / 32];
        read_packed_bytes(nibble_off, nibble_bytes, nibbles);
        read_packed_bytes(step_off, step_bytes, steps);

        for (uint16_t g = 0; g < step_bytes; ++g) {
            decode_group_32(nibbles + g * 16, steps[g], codes_out + g * 32);
        }
    } else {
        uint32_t off = rec->offset + (uint32_t)row * rec->cols;
        read_packed_bytes(off, columns, (uint8_t *)codes_out);
    }
    *shift_out = rec->shift;
    return STAGE3_MODEL_OK;
}

#ifdef __ez80__
int s3_dot_u8u8(const uint8_t *a, const uint8_t *b, unsigned int n32);
void s3_decode_dot_groups(const uint8_t *nibbles, const uint8_t *steps,
                          const uint8_t *xhl, unsigned int n32,
                          unsigned int *pqr_out);
void s3_decode_dot_groups_nor(const uint8_t *nibbles, const uint8_t *steps,
                              const uint8_t *xhl, unsigned int n32,
                              unsigned int *pq_out);
int s3_sparse_dot_32(const uint8_t *nib_ptr, const uint8_t *step_ptr,
                     const Stage3SparsePrep *sp);

/* Per-row R = sum(w_u) cache for grouped matrices (R >= 32, so 0 = uncached). */
#define R_CACHE_CAP 3328u
#define R_REC_MAP_CAP 80u
static uint16_t r_cache[R_CACHE_CAP];
static uint16_t r_cache_used = 0;
static const Stage3MatrixRecord *r_rec_keys[R_REC_MAP_CAP];
static uint16_t *r_rec_ptrs[R_REC_MAP_CAP];
static uint16_t r_rec_count = 0;

static uint16_t *get_r_cache_for_rec(const Stage3MatrixRecord *rec) {
    for (uint16_t i = 0; i < r_rec_count; ++i) {
        if (r_rec_keys[i] == rec) return r_rec_ptrs[i];
    }
    if (r_rec_count < R_REC_MAP_CAP && r_cache_used + rec->rows <= R_CACHE_CAP) {
        uint16_t *ptr = r_cache + r_cache_used;
        r_cache_used += rec->rows;
        r_rec_keys[r_rec_count] = rec;
        r_rec_ptrs[r_rec_count] = ptr;
        r_rec_count++;
        return ptr;
    }
    return NULL;
}

typedef struct {
    uint8_t chunk_idx;
    uint16_t chunk_off;
} FlashCursor;

static inline FlashCursor cursor_init(uint32_t offset) {
    uint8_t chunk_idx = (uint8_t)(offset >> 16);
    uint32_t base = (uint32_t)chunk_idx * STAGE3_CHUNK_SIZE;
    if (offset - base >= STAGE3_CHUNK_SIZE) {
        ++chunk_idx;
        base += STAGE3_CHUNK_SIZE;
    }
    FlashCursor c;
    c.chunk_idx = chunk_idx;
    c.chunk_off = (uint16_t)(offset - base);
    return c;
}

static inline __attribute__((always_inline)) const uint8_t *cursor_next_ptr(FlashCursor *cur, uint16_t length, uint8_t *scratch) {
    uint16_t avail = (uint16_t)(STAGE3_CHUNK_SIZE - cur->chunk_off);
    const uint8_t *ret;
    if (length <= avail) {
        ret = (const uint8_t *)(appvar_payloads[cur->chunk_idx] + cur->chunk_off);
    } else {
        memcpy(scratch, (const void *)(appvar_payloads[cur->chunk_idx] + cur->chunk_off), avail);
        memcpy(scratch + avail, (const void *)(appvar_payloads[cur->chunk_idx + 1]), length - avail);
        ret = scratch;
    }
    cur->chunk_off += length;
    if (cur->chunk_off >= STAGE3_CHUNK_SIZE) {
        cur->chunk_off -= STAGE3_CHUNK_SIZE;
        ++cur->chunk_idx;
    }
    return ret;
}

static inline int32_t requant32_l(int32_t num, int shift) {
    if (shift <= 0) return num << (-shift);
    int32_t half = (int32_t)1 << (shift - 1);
    if (num < 0) return -((-num + half) >> shift);
    return (num + half) >> shift;
}

static inline int16_t clip16_l(int32_t val) {
    if (val < -32768) return -32768;
    if (val > 32767) return 32767;
    return (int16_t)val;
}

/* w + 128 for every (step, code) pair, built once: 256 * 16 bytes, 16-byte aligned. */
__attribute__((aligned(16))) uint8_t s3_wu_table[256][16];
static bool wu_table_ready = false;
static uint8_t row_wu[STAGE3_MODEL_WIDTH];

static void build_wu_table(void) {
    for (int st = 0; st < 256; ++st) {
        for (int c = 0; c < 16; ++c) {
            int code = c >= 8 ? c - 16 : c;
            int w = code * st;
            if (w < -127) w = -127;
            if (w > 127) w = 127;
            s3_wu_table[st][c] = (uint8_t)(w + 128);
        }
    }
    wu_table_ready = true;
}

/* Exact dot product of one stored weight row with x (see Stage3XPrep):
     sum w*x = 256*T + U,  T = sum w*(xh-128),  U = sum w*xl
   With w_u = w + 128 and R = sum w_u:
     T = sum(w_u*xh) - 128*R - 128*sum(xh) + 16384*n
     U = sum(w_u*xl) - 128*sum(xl)
   |T| <= 127*128*256 < 2^23 and |U| <= 127*255*256 < 2^23, so both are exact
   when computed modulo 2^24 (24-bit unsigned int) and read back as signed. */
int stage3_dot_row_impl(void *context, const char *matrix_name, uint16_t row,
                        uint16_t columns, const Stage3XPrep *xp, int32_t *acc_out,
                        uint8_t *shift_out) {
    (void)context;
    const Stage3MatrixRecord *rec = find_record_cached(matrix_name);
    if (!rec || row >= rec->rows || columns != rec->cols) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }
    unsigned int P, Q, R;
    if (rec->is_grouped) {
        uint16_t nibble_bytes = rec->cols / 2;
        uint16_t step_bytes = rec->cols / 32;
        uint32_t total_nibbles = ((uint32_t)rec->rows * (uint32_t)rec->cols) / 2;
        uint32_t nibble_off = rec->offset + (uint32_t)row * nibble_bytes;
        uint32_t step_off = rec->offset + total_nibbles + (uint32_t)row * step_bytes;
        uint8_t nibbles[STAGE3_MODEL_WIDTH / 2];
        uint8_t steps[STAGE3_MODEL_WIDTH / 32];
        const uint8_t *nib_ptr = get_packed_ptr(nibble_off, nibble_bytes, nibbles);
        const uint8_t *step_ptr = get_packed_ptr(step_off, step_bytes, steps);
        unsigned int pqr[3];
        s3_decode_dot_groups(nib_ptr, step_ptr, xp->xhl, step_bytes, pqr);
        P = pqr[0];
        Q = pqr[1];
        R = pqr[2];
    } else {
        uint32_t off = rec->offset + (uint32_t)row * rec->cols;
        read_packed_bytes(off, columns, row_wu);
        R = 0;
        for (uint16_t c = 0; c < columns; ++c) {
            row_wu[c] = (uint8_t)(row_wu[c] ^ 0x80u); /* int8 -> w + 128 */
            R += row_wu[c];
        }
        unsigned int n32 = columns / 32;
        P = (unsigned int)s3_dot_u8u8(row_wu, xp->xh, n32);
        Q = (unsigned int)s3_dot_u8u8(row_wu, xp->xl, n32);
    }
    unsigned int T = P - 128u * R - 128u * (unsigned int)xp->sum_xh + 16384u * columns;
    unsigned int U = Q - 128u * (unsigned int)xp->sum_xl;
    int Ts = (int)(T & 0xFFFFFFu);
    int Us = (int)(U & 0xFFFFFFu);
    *acc_out = (int32_t)Ts * 256 + (int32_t)Us;
    *shift_out = rec->shift;
    return STAGE3_MODEL_OK;
}
#endif

#ifdef __ez80__
/* codes_out[k] = W[row][idx[k]] without decoding the whole row. */
int stage3_read_weight_cols_impl(void *context, const char *matrix_name,
                                 uint16_t row, uint16_t columns,
                                 const uint16_t *idx, uint8_t count,
                                 int8_t *codes_out, uint8_t *shift_out) {
    (void)context;
    const Stage3MatrixRecord *rec = find_record_cached(matrix_name);
    if (!rec || row >= rec->rows || columns != rec->cols) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }
    if (rec->is_grouped) {
        uint16_t nibble_bytes = rec->cols / 2;
        uint16_t step_bytes = rec->cols / 32;
        uint32_t total_nibbles = ((uint32_t)rec->rows * (uint32_t)rec->cols) / 2;
        uint32_t nibble_off = rec->offset + (uint32_t)row * nibble_bytes;
        uint32_t step_off = rec->offset + total_nibbles + (uint32_t)row * step_bytes;
        uint8_t nibbles[STAGE3_MODEL_WIDTH / 2];
        uint8_t steps[STAGE3_MODEL_WIDTH / 32];
        const uint8_t *nib_ptr = get_packed_ptr(nibble_off, nibble_bytes, nibbles);
        const uint8_t *step_ptr = get_packed_ptr(step_off, step_bytes, steps);
        for (uint8_t k = 0; k < count; ++k) {
            unsigned int c = idx[k];
            uint8_t byte = nib_ptr[c >> 1];
            uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            codes_out[k] = (int8_t)((int)s3_wu_table[step_ptr[c >> 5]][nib] - 128);
        }
    } else {
        uint8_t raw[STAGE3_MODEL_WIDTH];
        read_packed_bytes(rec->offset + (uint32_t)row * rec->cols, columns, raw);
        for (uint8_t k = 0; k < count; ++k) codes_out[k] = (int8_t)raw[idx[k]];
    }
    *shift_out = rec->shift;
    return STAGE3_MODEL_OK;
}

/* Fused sparse MoE down-projection dot product for 32 pre-selected columns. */
int stage3_sparse_dot_row_impl(void *context, const char *matrix_name,
                               uint16_t row, uint16_t columns,
                               const Stage3SparsePrep *sp,
                               int32_t *acc_out, uint8_t *shift_out) {
    (void)context;
    const Stage3MatrixRecord *rec = find_record_cached(matrix_name);
    if (!rec || row >= rec->rows || columns != rec->cols) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }
    unsigned int P = 0;
    if (rec->is_grouped) {
        uint16_t nibble_bytes = rec->cols / 2;
        uint16_t step_bytes = rec->cols / 32;
        uint32_t total_nibbles = ((uint32_t)rec->rows * (uint32_t)rec->cols) / 2;
        uint32_t nibble_off = rec->offset + (uint32_t)row * nibble_bytes;
        uint32_t step_off = rec->offset + total_nibbles + (uint32_t)row * step_bytes;
        uint8_t nibbles[STAGE3_MODEL_WIDTH / 2];
        uint8_t steps[STAGE3_MODEL_WIDTH / 32];
        const uint8_t *nib_ptr = get_packed_ptr(nibble_off, nibble_bytes, nibbles);
        const uint8_t *step_ptr = get_packed_ptr(step_off, step_bytes, steps);
        for (uint8_t k = 0; k < 32u; ++k) {
            uint8_t byte = nib_ptr[sp->byte_off[k]];
            uint8_t nib = sp->is_hi[k] ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t w_u = s3_wu_table[step_ptr[sp->grp_off[k]]][nib];
            P += (unsigned int)w_u * (unsigned int)sp->h_u8[k];
        }
        *acc_out = (int32_t)P - 128 * (int32_t)sp->sum_h;
    } else {
        uint8_t raw[STAGE3_MODEL_WIDTH];
        const uint8_t *raw_ptr = get_packed_ptr(rec->offset + (uint32_t)row * rec->cols, columns, raw);
        int acc = 0;
        for (uint8_t k = 0; k < 32u; ++k) {
            uint16_t c = ((uint16_t)sp->byte_off[k] << 1) | sp->is_hi[k];
            acc += (int)(int8_t)raw_ptr[c] * (int)sp->h_u8[k];
        }
        *acc_out = acc;
    }
    *shift_out = rec->shift;
    return STAGE3_MODEL_OK;
}

int stage3_dot_matrix_impl(void *context, const char *matrix_name,
                           uint16_t rows, uint16_t columns,
                           const Stage3XPrep *xp, int frac_delta,
                           int16_t *out) {
    (void)context;
    const Stage3MatrixRecord *rec = find_record_cached(matrix_name);
    if (!rec || rows != rec->rows || columns != rec->cols) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }
    int d = (int)rec->shift + frac_delta;
    unsigned int x_bias_hi = 16384u * columns - 128u * (unsigned int)xp->sum_xh;
    unsigned int x_bias_lo = 128u * (unsigned int)xp->sum_xl;
    unsigned int n32 = columns / 32u;

    if (rec->is_grouped) {
        uint16_t nibble_bytes = rec->cols / 2;
        uint16_t step_bytes = rec->cols / 32;
        uint32_t total_nibbles = ((uint32_t)rec->rows * (uint32_t)rec->cols) / 2;
        FlashCursor nib_cur = cursor_init(rec->offset);
        FlashCursor step_cur = cursor_init(rec->offset + total_nibbles);
        uint16_t *r_ptr = get_r_cache_for_rec(rec);
        static uint8_t nibbles[STAGE3_MODEL_WIDTH / 2];
        static uint8_t steps[STAGE3_MODEL_WIDTH / 32];

        for (uint16_t r = 0; r < rows; ++r) {
            const uint8_t *nib_p = cursor_next_ptr(&nib_cur, nibble_bytes, nibbles);
            const uint8_t *step_p = cursor_next_ptr(&step_cur, step_bytes, steps);
            unsigned int P, Q, R;
            uint16_t r_cached = r_ptr ? r_ptr[r] : 0u;
            if (r_cached != 0u) {
                unsigned int pq[2];
                s3_decode_dot_groups_nor(nib_p, step_p, xp->xhl, n32, pq);
                P = pq[0];
                Q = pq[1];
                R = r_cached;
            } else {
                unsigned int pqr[3];
                s3_decode_dot_groups(nib_p, step_p, xp->xhl, n32, pqr);
                P = pqr[0];
                Q = pqr[1];
                R = pqr[2];
                if (r_ptr) r_ptr[r] = (uint16_t)R;
            }
            unsigned int T = P - 128u * R + x_bias_hi;
            unsigned int U = Q - x_bias_lo;
            int Ts = (int)(T & 0xFFFFFFu);
            int Us = (int)(U & 0xFFFFFFu);
            int32_t acc = (int32_t)Ts * 256 + (int32_t)Us;
            int32_t scaled = (d >= 0) ? requant32_l(acc, d) : (int32_t)((int64_t)acc << (-d));
            out[r] = clip16_l(scaled);
        }
    } else {
        FlashCursor cur = cursor_init(rec->offset);
        for (uint16_t r = 0; r < rows; ++r) {
            const uint8_t *raw_p = cursor_next_ptr(&cur, columns, row_wu);
            unsigned int R = 0;
            for (uint16_t c = 0; c < columns; ++c) {
                uint8_t wu = (uint8_t)(raw_p[c] ^ 0x80u);
                row_wu[c] = wu;
                R += wu;
            }
            unsigned int P = (unsigned int)s3_dot_u8u8(row_wu, xp->xh, n32);
            unsigned int Q = (unsigned int)s3_dot_u8u8(row_wu, xp->xl, n32);
            unsigned int T = P - 128u * R + x_bias_hi;
            unsigned int U = Q - x_bias_lo;
            int Ts = (int)(T & 0xFFFFFFu);
            int Us = (int)(U & 0xFFFFFFu);
            int32_t acc = (int32_t)Ts * 256 + (int32_t)Us;
            int32_t scaled = (d >= 0) ? requant32_l(acc, d) : (int32_t)((int64_t)acc << (-d));
            out[r] = clip16_l(scaled);
        }
    }
    return STAGE3_MODEL_OK;
}

int stage3_sparse_dot_matrix_impl(void *context, const char *matrix_name,
                                  uint16_t rows, uint16_t columns,
                                  const Stage3SparsePrep *sp,
                                  int16_t *residual) {
    (void)context;
    const Stage3MatrixRecord *rec = find_record_cached(matrix_name);
    if (!rec || rows != rec->rows || columns != rec->cols) {
        return STAGE3_MODEL_PARAMETER_READ_FAILED;
    }
    int d = (int)rec->shift + 6 - 7;
    if (rec->is_grouped) {
        uint16_t nibble_bytes = rec->cols / 2;
        uint16_t step_bytes = rec->cols / 32;
        uint32_t total_nibbles = ((uint32_t)rec->rows * (uint32_t)rec->cols) / 2;
        FlashCursor nib_cur = cursor_init(rec->offset);
        FlashCursor step_cur = cursor_init(rec->offset + total_nibbles);
        static uint8_t nibbles[STAGE3_MODEL_WIDTH / 2];
        static uint8_t steps[STAGE3_MODEL_WIDTH / 32];
        int32_t bias = 128 * (int32_t)sp->sum_h;

        for (uint16_t r = 0; r < rows; ++r) {
            const uint8_t *nib_p = cursor_next_ptr(&nib_cur, nibble_bytes, nibbles);
            const uint8_t *step_p = cursor_next_ptr(&step_cur, step_bytes, steps);
            int32_t P = (int32_t)s3_sparse_dot_32(nib_p, step_p, sp);
            int32_t acc = P - bias;
            int32_t delta = (d >= 0) ? requant32_l(acc, d) : (int32_t)acc << (-d);
            residual[r] = clip16_l((int32_t)residual[r] + delta);
        }
    } else {
        FlashCursor cur = cursor_init(rec->offset);
        uint8_t raw[STAGE3_MODEL_WIDTH];
        for (uint16_t r = 0; r < rows; ++r) {
            const uint8_t *raw_p = cursor_next_ptr(&cur, columns, raw);
            int acc = 0;
            for (uint8_t k = 0; k < 32u; ++k) {
                uint16_t c = ((uint16_t)sp->byte_off[k] << 1) | sp->is_hi[k];
                acc += (int)(int8_t)raw_p[c] * (int)sp->h_u8[k];
            }
            int32_t delta = (d >= 0) ? requant32_l(acc, d) : (int32_t)acc << (-d);
            residual[r] = clip16_l((int32_t)residual[r] + delta);
        }
    }
    return STAGE3_MODEL_OK;
}
#endif

int stage3_read_embedding_row_impl(void *context, uint16_t token_id,
                                   int8_t codes_out[STAGE3_MODEL_WIDTH],
                                   uint16_t *scale_q16_out) {
    (void)context;
    if (token_id >= STAGE3_MODEL_VOCAB) return STAGE3_MODEL_PARAMETER_READ_FAILED;

    uint32_t w_off = STAGE3_EMBEDDING_WEIGHTS_OFFSET + (uint32_t)token_id * STAGE3_MODEL_WIDTH;
    read_packed_bytes(w_off, STAGE3_MODEL_WIDTH, (uint8_t *)codes_out);

    uint32_t s_off = STAGE3_EMBEDDING_SCALE_OFFSET + (uint32_t)token_id * 2;
    uint8_t s_buf[2];
    read_packed_bytes(s_off, 2, s_buf);
    *scale_q16_out = (uint16_t)s_buf[0] | ((uint16_t)s_buf[1] << 8);

    return STAGE3_MODEL_OK;
}

void stage3_archive_loader_set_payloads(const volatile uint8_t *payloads[STAGE3_WEIGHT_APPVAR_COUNT]) {
    for (uint16_t i = 0; i < STAGE3_WEIGHT_APPVAR_COUNT; ++i) {
        appvar_payloads[i] = payloads[i];
    }
}

bool stage3_archive_loader_init(Stage3ModelIO *io_out) {
    if (!io_out) return false;

#ifdef HAVE_CALC_ARCHIVE
    for (uint16_t i = 0; i < STAGE3_WEIGHT_APPVAR_COUNT; ++i) {
        if (!find_archived_appvar_payload(stage3_appvar_names[i], &appvar_payloads[i])) {
            return false;
        }
    }
#endif

    /* Cache final_norm into static RAM */
    uint8_t fn_buf[STAGE3_MODEL_WIDTH * 2];
    read_packed_bytes(STAGE3_FINAL_NORM_OFFSET, STAGE3_MODEL_WIDTH * 2, fn_buf);
    for (uint16_t j = 0; j < STAGE3_MODEL_WIDTH; ++j) {
        cached_final_norm[j] = (int16_t)((uint16_t)fn_buf[2 * j] | ((uint16_t)fn_buf[2 * j + 1] << 8));
    }

    const volatile uint8_t *tab_payload = appvar_payloads[STAGE3_TAB_APPVAR_INDEX];
    const uint8_t *sig_ptr = (const uint8_t *)(tab_payload + STAGE3_SIGMOID_TABLE_OFFSET);
    const uint8_t *exp_ptr = (const uint8_t *)(tab_payload + STAGE3_EXP_TABLE_OFFSET);

    io_out->context = NULL;
    io_out->read_weight_row = stage3_read_weight_row_impl;
    io_out->read_embedding_row = stage3_read_embedding_row_impl;
    io_out->dot_row = NULL;
    io_out->read_weight_cols = NULL;
    io_out->sparse_dot_row = NULL;
    io_out->dot_matrix = NULL;
    io_out->sparse_dot_matrix = NULL;
#ifdef __ez80__
    /* The decode table must be 16-byte aligned for s3_decode_dot_groups. */
    if ((((uintptr_t)s3_wu_table) & 15u) == 0) {
        if (!wu_table_ready) build_wu_table();
        io_out->dot_row = stage3_dot_row_impl;
        io_out->read_weight_cols = stage3_read_weight_cols_impl;
        io_out->sparse_dot_row = stage3_sparse_dot_row_impl;
        io_out->dot_matrix = stage3_dot_matrix_impl;
        io_out->sparse_dot_matrix = stage3_sparse_dot_matrix_impl;
    }
#endif
    io_out->final_norm_q12 = cached_final_norm;
    io_out->sigmoid_u8 = sig_ptr;
    io_out->exp_u8 = exp_ptr;

    loader_ready = true;
    return true;
}
