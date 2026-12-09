/* S3-K6: Top-32 selection over 256 uint8 values (6 calls per token), ties -> lowest index.
 *
 * Contract: `select_top32(const uint8_t vals[256], uint8_t out_indices[32])`
 *   Must write the exact 32 indices of the largest 32 values (in descending value order,
 *   ties broken by lowest index; or any order as long as the set of 32 indices matches
 *   the exact reference). Let's require exact sorted-by-index or exact top-32 set + tie-break!
 */
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"

#define VEC_LEN 256
#define TOP_K 32
#define NUM_VECS 6

static uint8_t test_vecs[NUM_VECS][VEC_LEN];
static uint8_t ref_mask[NUM_VECS][VEC_LEN];

// EVOLVE-BLOCK-START
/* Writes 32 selected indices into out_indices[0..31]. Ties MUST go to the lowest index. */
void select_top32(const uint8_t vals[VEC_LEN], uint8_t out_indices[TOP_K]) {
    static uint8_t hist[256];
    memset(hist, 0, sizeof hist);
    {
        const uint8_t *p = vals;
        const uint8_t *end = vals + VEC_LEN;
        do {
            ++hist[p[0]];
            ++hist[p[1]];
            ++hist[p[2]];
            ++hist[p[3]];
            ++hist[p[4]];
            ++hist[p[5]];
            ++hist[p[6]];
            ++hist[p[7]];
            p += 8;
        } while (p != end);
    }
    /* Find threshold. A uint8 count wraps to 0 only if all 256 values are
     * equal; then t falls to 0 and the scan below still yields indices 0..31. */
    unsigned int above = 0;
    const uint8_t *h = hist + 255;
    while (h != hist) {
        unsigned int c = *h;
        if (above + c >= TOP_K) break;
        above += c;
        --h;
    }
    unsigned int rem = TOP_K - above;
    uint8_t tv = (uint8_t)(h - hist);
    uint8_t *o = out_indices;
    uint8_t *o_end = out_indices + TOP_K;
    const uint8_t *vp = vals;
    uint8_t i = 0;
    /* Guaranteed to collect exactly 32 before running off the end. */
    for (;;) {
        uint8_t v = *vp++;
        if (v >= tv) {
            if (v != tv) {
                *o++ = i;
                if (o == o_end) break;
            } else if (rem) {
                *o++ = i;
                --rem;
                if (o == o_end) break;
            }
        }
        ++i;
    }
}
// EVOLVE-BLOCK-END

static void build_test_vecs_and_ref(void) {
    uint32_t s = 0x12345678UL;
    for (unsigned int v = 0; v < NUM_VECS; ++v) {
        for (unsigned int i = 0; i < VEC_LEN; ++i) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            if (v == 0) test_vecs[v][i] = (uint8_t)(s & 255u);                  /* uniform random */
            else if (v == 1) test_vecs[v][i] = 42u;                             /* all equal (tie test) */
            else if (v == 2) test_vecs[v][i] = (i & 7u) == 0 ? (uint8_t)(s & 255u) : 0u; /* sparse */
            else if (v == 3) test_vecs[v][i] = (uint8_t)((255u - i) & 15u);     /* descending ties */
            else if (v == 4) test_vecs[v][i] = (uint8_t)(i & 31u);              /* ascending ties */
            else test_vecs[v][i] = (s & 3u) == 0 ? 255u : (uint8_t)(s & 127u);  /* saturated 255s */
        }
        /* Reference histogram with lowest-index tie-break */
        uint16_t hist[256] = {0};
        for (unsigned int i = 0; i < VEC_LEN; ++i) hist[test_vecs[v][i]]++;
        unsigned int above = 0;
        int thresh = 255;
        while (thresh >= 0 && above + hist[thresh] < TOP_K) {
            above += hist[thresh];
            thresh--;
        }
        memset(ref_mask[v], 0, VEC_LEN);
        unsigned int rem = TOP_K - above;
        for (unsigned int i = 0; i < VEC_LEN; ++i) {
            if (test_vecs[v][i] > thresh) ref_mask[v][i] = 1;
            else if (test_vecs[v][i] == thresh && rem > 0) { ref_mask[v][i] = 1; rem--; }
        }
    }
}

static uint32_t verify_all(void) {
    uint32_t mism = 0;
    uint8_t out[TOP_K];
    for (unsigned int v = 0; v < NUM_VECS; ++v) {
        select_top32(test_vecs[v], out);
        uint8_t got_mask[VEC_LEN] = {0};
        for (unsigned int k = 0; k < TOP_K; ++k) {
            if (got_mask[out[k]]) mism++;
            got_mask[out[k]] = 1;
        }
        for (unsigned int i = 0; i < VEC_LEN; ++i) {
            if (got_mask[i] != ref_mask[v][i]) mism++;
        }
    }
    return mism;
}

static void run_6_calls(void) {
    uint8_t out[TOP_K];
    for (unsigned int v = 0; v < NUM_VECS; ++v) {
        select_top32(test_vecs[v], out);
    }
}

int main(void) {
    eclipse_result_block_begin();
    build_test_vecs_and_ref();
    uint32_t mism = verify_all();
    uint32_t samples[5];
    run_6_calls();
    for (int rep = 0; rep < 5; ++rep) {
        start_32k_tick_timer_on_timer_2();
        run_6_calls();
        samples[rep] = read_32k_tick_timer_on_timer_2();
    }
    for (int i = 1; i < 5; ++i) {
        uint32_t v = samples[i]; int j = i;
        while (j > 0 && samples[j - 1] > v) { samples[j] = samples[j - 1]; --j; }
        samples[j] = v;
    }
    eclipse_result_block_record("k6_mism", mism);
    eclipse_result_block_record("k6_ticks", samples[2]);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
