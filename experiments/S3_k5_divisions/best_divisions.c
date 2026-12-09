/* S3-K5: Exact rounding divides by 255 and 127 (ties away from zero) for Stage 3 minGRU.
 *
 * Exact contract for all n in [-32640, 32640]:
 *   div_round_255(n) == sign(n) * ((|n| + 127) / 255)
 *   div_round_127(n) == sign(n) * ((|n| + 63) / 127)
 */
#include <stdint.h>

#ifdef __EZ80__
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#else
#include <stdio.h>
#endif

// EVOLVE-BLOCK-START
static inline int32_t div_round_255(int32_t n) {
    unsigned int mag = (unsigned int)(n < 0 ? -n : n);
    unsigned int x = mag + 127u;
    /* exact floor(x/255) for x < 65535, 24-bit adds and shifts only */
    unsigned int q = (x + 1u + (x >> 8)) >> 8;
    return n < 0 ? -(int32_t)q : (int32_t)q;
}

static inline int32_t div_round_127(int32_t n) {
    unsigned int mag = (unsigned int)(n < 0 ? -n : n);
    unsigned int x = mag + 63u;
    /* q0 in {q-1, q} (proved: x>>7 undershoots q by at most 3); one correction makes it exact */
    unsigned int q = (x + 1u + (x >> 7)) >> 7;
    unsigned int rem = x - ((q << 7) - q);
    q += (rem >= 127u);
    return n < 0 ? -(int32_t)q : (int32_t)q;
}
// EVOLVE-BLOCK-END

#ifdef __EZ80__
static volatile int32_t sink;

static void bench_2560_divides(void) {
    int32_t acc = 0;
    for (int i = 0; i < 1280; ++i) {
        int32_t n = (int32_t)(i * 51 - 32640);
        acc += div_round_255(n);
        acc += div_round_127(n);
    }
    sink = acc;
}

int main(void) {
    eclipse_result_block_begin();
    uint32_t samples[5];
    bench_2560_divides();
    for (int rep = 0; rep < 5; ++rep) {
        start_32k_tick_timer_on_timer_2();
        bench_2560_divides();
        samples[rep] = read_32k_tick_timer_on_timer_2();
    }
    for (int i = 1; i < 5; ++i) {
        uint32_t v = samples[i];
        int j = i;
        while (j > 0 && samples[j - 1] > v) { samples[j] = samples[j - 1]; --j; }
        samples[j] = v;
    }
    eclipse_result_block_record("k5_ticks", samples[2]);
    eclipse_result_block_record("k5_sink", (uint32_t)sink);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
#else
int main(void) {
    int32_t sum = 0;
    for (int32_t n = -32640; n <= 32640; ++n) {
        int32_t mag = n < 0 ? -n : n;
        int32_t ref255 = (mag + 127) / 255;
        if (n < 0) ref255 = -ref255;
        int32_t got255 = div_round_255(n);
        if (got255 != ref255) {
            printf("MISMATCH255 n=%d got=%d ref=%d\n", (int)n, (int)got255, (int)ref255);
            return 1;
        }
        int32_t ref127 = (mag + 63) / 127;
        if (n < 0) ref127 = -ref127;
        int32_t got127 = div_round_127(n);
        if (got127 != ref127) {
            printf("MISMATCH127 n=%d got=%d ref=%d\n", (int)n, (int)got127, (int)ref127);
            return 1;
        }
        sum += got255 + got127;
    }
    printf("EXHAUSTIVE_OK sum=%d\n", (int)sum);
    return 0;
}
#endif
