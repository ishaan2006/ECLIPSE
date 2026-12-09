/* calc/eclipse_common/eclipse_cycle_timer.h
   Timer 2 counts CPU cycles (TIMER_CPU, 48 MHz). Benchmarks must not use usbdrvce, which owns Timer 2.
   Never touch Timer 3 (TI-OS USB). Names verified against CEdev v15.0 include/sys/timers.h. */
#ifndef ECLIPSE_CYCLE_TIMER_H
#define ECLIPSE_CYCLE_TIMER_H
#include <stdint.h>
#include <sys/timers.h>

static inline void start_cpu_cycle_counter_on_timer_2(void) {
    timer_Disable(2);
    timer_Set(2, 0);
    timer_Enable(2, TIMER_CPU, TIMER_NOINT, TIMER_UP);
}

/* timer_Get() spins forever on a TIMER_CPU timer (atomic_load_32 never sees a stable count at 48 MHz).
   CEdev sys/timers.h says to use timer_GetSafe() for timers ticking at 1 MHz or more. */
static inline uint32_t read_cpu_cycle_counter_on_timer_2(void) {
    return timer_GetSafe(2, TIMER_UP);
}

/* 32768 Hz timer for long measurements (about 512 s before the 24-bit count wraps). One tick is about 30.5 us.
   Used when a single measured region is far longer than the 24-bit range of the 48 MHz CPU timer. */
static inline void start_32k_tick_timer_on_timer_2(void) {
    timer_Disable(2);
    timer_Set(2, 0);
    timer_Enable(2, TIMER_32K, TIMER_NOINT, TIMER_UP);
}

static inline uint32_t read_32k_tick_timer_on_timer_2(void) {
    return timer_GetSafe(2, TIMER_UP);
}

#endif
