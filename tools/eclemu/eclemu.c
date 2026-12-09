/* eclemu: headless CEmu-based test harness for ECLIPSE (TI-84 Plus CE).
 *
 * Built on the CEmu core (GPLv3, https://github.com/CE-Programming/CEmu) with a
 * single per-instruction hook added to cpu.c (see patches/cpu_inst_hook.patch).
 *
 * What it adds over CEmu for debugging ECLCHAT:
 *   - script-driven runs (boot, send files, press keys, wait, run until a symbol)
 *   - symbol-aware cycle profiler: self cycles per function (program + OS/libc in ROM)
 *     and inclusive cycles via periodic stack walks
 *   - per-call timing of watched symbols (e.g. stage3_model_step = one token)
 *   - stack high-water mark with the call chain that reached it
 *   - stack overflow / reset ("RAM Cleared") detection with a backtrace
 *   - LCD screenshots (PPM) and a text-ish summary report
 *
 * Usage: eclemu --rom calc.rom --syms ECLCHAT.syms [--script run.txt] [--trace]
 * Script commands are documented in README.md.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <glob.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cemu.h"
#include "cpu.h"
#include "mem.h"
#include "schedule.h"
#include "link.h"
#include "lcd.h"

/* ---------- CE memory layout ---------- */
#define STACK_TOP     0xD1A87Eu  /* toolchain STACK_HIGH */
#define STACK_BOTTOM  0xD1987Eu  /* 4 KB C stack ends here; below is OS RAM */
#define USERMEM       0xD1A881u
#define VRAM          0xD40000u

/* ---------- symbols ---------- */
typedef struct {
    uint32_t addr;
    char *name;
    uint64_t self;       /* self cycles */
    uint64_t incl;       /* inclusive cycles (stack-walk samples * period) */
    uint64_t calls;      /* entries observed (PC == addr) */
    uint32_t last_mark;  /* sample id, to count once per sample */
    /* watch */
    bool watched;
    uint64_t watch_last;
    uint64_t watch_total, watch_min, watch_max, watch_n;
} sym_t;

static sym_t *syms = NULL;
static size_t nsyms = 0, capsyms = 0;
static uint32_t prog_lo = 0xFFFFFFFF, prog_hi = 0;

typedef struct { uint32_t addr, size; char *name; } dsym_t;
static dsym_t *dsyms = NULL;
static size_t ndsyms = 0;

static int sym_cmp(const void *a, const void *b) {
    const sym_t *x = a, *y = b;
    return (x->addr > y->addr) - (x->addr < y->addr);
}

static void add_sym(uint32_t addr, const char *name) {
    if (nsyms == capsyms) {
        capsyms = capsyms ? capsyms * 2 : 1024;
        syms = realloc(syms, capsyms * sizeof(sym_t));
    }
    memset(&syms[nsyms], 0, sizeof(sym_t));
    syms[nsyms].addr = addr;
    syms[nsyms].name = strdup(name);
    syms[nsyms].watch_min = UINT64_MAX;
    nsyms++;
}

/* Accepts `nm -n` output ("00d1a89e T _main") or "addr name" lines. */
static bool load_syms(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return false; }
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char a[64], t[8], n[400];
        uint32_t addr;
        unsigned dsize = 0;
        if (sscanf(line, "%63s D %399s %u", a, n, &dsize) >= 2 && strstr(line, " D ")) {
            dsyms = realloc(dsyms, (ndsyms + 1) * sizeof(dsym_t));
            dsyms[ndsyms].addr = (uint32_t)strtoul(a, NULL, 16);
            dsyms[ndsyms].size = dsize;
            dsyms[ndsyms].name = strdup(n);
            ndsyms++;
            continue;
        }
        if (sscanf(line, "%63s %7s %399s", a, t, n) == 3) {
            addr = (uint32_t)strtoul(a, NULL, 16);
            if (!(t[0] == 'T' || t[0] == 't' || t[0] == 'A')) continue;
            if (t[0] == 'A' && addr >= 0x400000) continue;     /* absolute RAM equates */
            if (t[0] == 'A' && n[0] != '_') continue;          /* keep ROM libcall entry points */
            if (addr == 0) continue;
            if (strncmp(n, ".L", 2) == 0) continue;
            add_sym(addr, n);
            if (t[0] == 'T' || t[0] == 't') {
                if (addr >= 0xD00000) {
                    if (addr < prog_lo) prog_lo = addr;
                    if (addr > prog_hi) prog_hi = addr;
                }
            }
        } else if (sscanf(line, "%63s %399s", a, n) == 2) {
            add_sym((uint32_t)strtoul(a, NULL, 16), n);
        }
    }
    fclose(f);
    qsort(syms, nsyms, sizeof(sym_t), sym_cmp);
    if (prog_hi) prog_hi += 0x4000; /* last function body */
    fprintf(stderr, "[eclemu] %zu symbols, program code %06X..%06X\n", nsyms, prog_lo, prog_hi);
    return true;
}

/* Returns index of the symbol containing addr, or -1. ROM addresses outside
   known entry points are bucketed as "rom:<64KB page>". */
static long find_sym(uint32_t addr) {
    if (!nsyms) return -1;
    size_t lo = 0, hi = nsyms;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (syms[mid].addr <= addr) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return -1;
    long i = (long)lo - 1;
    /* Don't attribute RAM addresses to ROM symbols or vice versa. */
    if ((addr >= 0xD00000) != (syms[i].addr >= 0xD00000)) return -1;
    /* ROM libcall entries are jump-table stubs; real bodies live elsewhere in ROM. */
    if (addr < 0xD00000 && addr - syms[i].addr > 0x40) return -1;
    return i;
}

static long sym_by_name(const char *name) {
    for (size_t i = 0; i < nsyms; i++) {
        if (!strcmp(syms[i].name, name)) return (long)i;
        if (syms[i].name[0] == '_' && !strcmp(syms[i].name + 1, name)) return (long)i;
    }
    return -1;
}

/* ---------- unknown-ROM buckets (OS code that is not a libcall entry) ---------- */
#define ROM_BUCKET_SHIFT 8
static uint64_t rom_bucket[0x400000 >> ROM_BUCKET_SHIFT];
static uint64_t other_cycles = 0;

/* ---------- profiler state ---------- */
static bool profiling = false;
static bool trace_enabled = false;
static uint64_t last_total = 0;
static uint32_t last_pc = 0;
static long last_sym = -1;
static uint64_t prof_start_cycles = 0, prof_cycles = 0;
static uint64_t sample_period = 2048, next_sample = 0;
static uint32_t sample_id = 0;
static uint64_t samples = 0;

/* stack monitoring */
static bool in_program = false;       /* program has been entered since launch */
static uint32_t min_sp = 0xFFFFFF;
static uint32_t min_sp_pc = 0;
static char min_sp_chain[2048];
static bool overflow_hit = false;
static char overflow_report[4096];
static bool reset_hit = false;
static uint64_t reset_cycles = 0;

/* hash_at: on each entry to a code symbol, FNV-1a hash a data region */
static long hash_sym = -1;
static uint32_t hash_addr = 0, hash_len = 0;
static FILE *hash_out = NULL;
static uint64_t hash_n = 0;

static long dsym_by_name(const char *name) {
    for (size_t i = 0; i < ndsyms; i++) {
        if (!strcmp(dsyms[i].name, name)) return (long)i;
        if (dsyms[i].name[0] == '_' && !strcmp(dsyms[i].name + 1, name)) return (long)i;
        /* function-local statics look like _func.var */
        const char *dot = strrchr(dsyms[i].name, '.');
        if (dot && !strcmp(dot + 1, name)) return (long)i;
    }
    return -1;
}

/* run-until conditions */
static long until_sym = -1;
static uint64_t until_count = 0;
static bool until_met = false;
static bool stop_on_overflow = true;

static inline uint32_t peek24(uint32_t a) {
    return mem_peek_byte(a) | (mem_peek_byte(a + 1) << 8) | ((uint32_t)mem_peek_byte(a + 2) << 16);
}

static bool is_call_site(uint32_t ret) {
    /* ADL call nn = 4 bytes: CD lo mid hi. Conditional calls C4/CC/D4/DC/E4/EC/F4/FC. */
    if (ret < 4) return false;
    uint8_t op = mem_peek_byte(ret - 4);
    if (op == 0xCD) return true;
    if ((op & 0xC7) == 0xC4) return true;
    /* call (hl)-style via __indcall jumps are not visible; that's fine. */
    return false;
}

/* Call chain from the IX frame-pointer chain (CE toolchain __frameset frames:
   [IX] = caller's IX, [IX+3] = return address), plus the first return address
   between SP and IX for leaf functions that build no frame. */
static bool in_prog_code(uint32_t v) { return v >= prog_lo && v < prog_hi; }

static int walk_stack(uint32_t sp, uint32_t *out, int max) {
    int n = 0;
    uint32_t ix = cpu.registers.IX;
    if (sp < 0xD00000 || sp > STACK_TOP) return 0;
    /* leaf: return address between SP and the current frame */
    uint32_t lim = (ix > sp && ix <= STACK_TOP) ? ix : (sp + 64 < STACK_TOP ? sp + 64 : STACK_TOP);
    for (uint32_t a = sp; a + 2 < lim && n < max; a++) {
        uint32_t v = peek24(a);
        if (in_prog_code(v) && is_call_site(v)) { out[n++] = v - 4; break; }
    }
    uint32_t prev = 0;
    while (n < max && ix > prev && ix >= sp && ix + 5 <= STACK_TOP) {
        uint32_t ret = peek24(ix + 3);
        if (!(in_prog_code(ret) || ret < 0x400000)) break;
        if (in_prog_code(ret) && is_call_site(ret)) out[n++] = ret - 4;
        else if (ret >= 0x400000) break;
        prev = ix;
        ix = peek24(ix);
    }
    return n;
}

static void format_chain(uint32_t pc, uint32_t sp, char *buf, size_t len) {
    uint32_t fr[64];
    int n = walk_stack(sp, fr, 64);
    size_t off = 0;
    long s = find_sym(pc);
    off += snprintf(buf + off, len - off, "  #0 %06X %s\n", pc, s >= 0 ? syms[s].name : "?");
    for (int i = 0; i < n && off < len - 80; i++) {
        long t = find_sym(fr[i]);
        off += snprintf(buf + off, len - off, "  #%d %06X %s\n", i + 1, fr[i], t >= 0 ? syms[t].name : "?");
    }
}

static void take_sample(uint32_t pc) {
    uint32_t fr[128];
    uint32_t sp = cpu.registers.SPL;
    int n = walk_stack(sp, fr, 128);
    sample_id++;
    samples++;
    long s = find_sym(pc);
    if (s >= 0) { syms[s].incl += sample_period; syms[s].last_mark = sample_id; }
    for (int i = 0; i < n; i++) {
        long t = find_sym(fr[i]);
        if (t >= 0 && syms[t].last_mark != sample_id) {
            syms[t].last_mark = sample_id;
            syms[t].incl += sample_period;
        }
    }
}

static void hook(uint32_t pc) {
    uint64_t total = sched_total_cycles();
    uint32_t sp = cpu.registers.SPL;

    /* attribute elapsed cycles to the previous instruction */
    if (profiling) {
        uint64_t d = total - last_total;
        if (d < 100000) {
            if (last_sym >= 0) syms[last_sym].self += d;
            else if (last_pc < 0x400000) rom_bucket[last_pc >> ROM_BUCKET_SHIFT] += d;
            else other_cycles += d;
        }
        if (total >= next_sample) {
            take_sample(pc);
            next_sample = total + sample_period;
        }
    }
    last_total = total;
    last_pc = pc;

    long s = -1;
    bool pc_in_prog = (pc >= prog_lo && pc < prog_hi);
    if (pc_in_prog || pc < 0x400000) s = find_sym(pc);
    last_sym = s;

    if (pc_in_prog) in_program = true;

    /* symbol entry bookkeeping */
    if (s >= 0 && syms[s].addr == pc) {
        sym_t *y = &syms[s];
        y->calls++;
        if (y->watched) {
            if (y->watch_last) {
                uint64_t d = total - y->watch_last;
                y->watch_total += d; y->watch_n++;
                if (d < y->watch_min) y->watch_min = d;
                if (d > y->watch_max) y->watch_max = d;
            }
            y->watch_last = total;
            if (trace_enabled)
                fprintf(stderr, "[watch] %s #%" PRIu64 " at cycle %" PRIu64 "\n", y->name, y->calls, total);
        }
        if (s == until_sym && y->calls >= until_count) until_met = true;
        if (s == hash_sym && hash_out) {
            uint32_t h = 0x811C9DC5u;
            for (uint32_t k = 0; k < hash_len; k++) h = (h ^ mem_peek_byte(hash_addr + k)) * 0x01000193u;
            fprintf(hash_out, "%" PRIu64 " %08x\n", hash_n++, h);
            fflush(hash_out);
        }
    }

    /* stack watermark while our program is on the stack */
    /* Only SP values near the stack count. Some toolchain helpers (e.g.
       __lldvrmu.hijack) briefly point SP at static operands far away; those are
       not overflows. A real overflow also trips CEmu's stack-limit NMI. */
    if (in_program && sp >= STACK_BOTTOM - 0x800 && sp <= STACK_TOP) {
        if (sp < min_sp && (pc_in_prog || pc < 0x400000)) {
            min_sp = sp;
            min_sp_pc = pc;
            format_chain(pc, sp, min_sp_chain, sizeof min_sp_chain);
        }
        if (sp < STACK_BOTTOM && !overflow_hit) {
            overflow_hit = true;
            char chain[3000];
            format_chain(pc, sp, chain, sizeof chain);
            snprintf(overflow_report, sizeof overflow_report,
                     "STACK OVERFLOW: SP=%06X is %u bytes below the 4 KB stack (bottom %06X)\n%s",
                     sp, STACK_BOTTOM - sp, STACK_BOTTOM, chain);
            fprintf(stderr, "\n[eclemu] %s\n", overflow_report);
        }
    }

    /* reset detection: execution at the reset vector after the program ran */
    if (in_program && pc == 0x000000 && !reset_hit) {
        reset_hit = true;
        reset_cycles = total;
        fprintf(stderr, "\n[eclemu] CALCULATOR RESET detected at cycle %" PRIu64 "\n", total);
    }
}

/* ---------- CEmu frontend callbacks ---------- */
void gui_console_clear(void) {}
void gui_console_printf(const char *fmt, ...) { if (!trace_enabled) return; va_list a; va_start(a, fmt); vfprintf(stderr, fmt, a); va_end(a); }
void gui_console_err_printf(const char *fmt, ...) { va_list a; va_start(a, fmt); vfprintf(stderr, fmt, a); va_end(a); }
asic_rev_t gui_handle_reset(const boot_ver_t *boot_ver, asic_rev_t loaded_rev, asic_rev_t default_rev, emu_device_t device, bool *python) {
    (void)boot_ver; (void)loaded_rev; (void)device; (void)python;
    return default_rev;
}

/* ---------- helpers ---------- */
static double cpu_hz(void) { return (double)sched_get_clock_rate(CLOCK_CPU); }

static uint64_t emu_ms_total = 0;
static void run_ms(uint64_t ms) {
    while (ms) {
        uint64_t step = ms > 100 ? 100 : ms;
        emu_run(step);
        emu_ms_total += step;
        ms -= step;
        if ((overflow_hit && stop_on_overflow) || reset_hit) return;
    }
}

typedef struct { const char *name; int row, col; } keydef_t;
static const keydef_t keys[] = {
    {"graph",1,0},{"trace",1,1},{"zoom",1,2},{"window",1,3},{"y=",1,4},{"yequ",1,4},{"2nd",1,5},{"mode",1,6},{"del",1,7},
    {"on",2,0},{"sto",2,1},{"ln",2,2},{"log",2,3},{"sq",2,4},{"inv",2,5},{"math",2,6},{"alpha",2,7},
    {"0",3,0},{"1",3,1},{"4",3,2},{"7",3,3},{",",3,4},{"sin",3,5},{"apps",3,6},{"xtn",3,7},
    {".",4,0},{"2",4,1},{"5",4,2},{"8",4,3},{"(",4,4},{"cos",4,5},{"prgm",4,6},{"stat",4,7},
    {"neg",5,0},{"3",5,1},{"6",5,2},{"9",5,3},{")",5,4},{"tan",5,5},{"vars",5,6},
    {"enter",6,0},{"+",6,1},{"-",6,2},{"*",6,3},{"/",6,4},{"^",6,5},{"clear",6,6},
    {"down",7,0},{"left",7,1},{"right",7,2},{"up",7,3},
    {NULL,0,0}
};
/* alpha letters -> key (used by `type`) */
static const char *alpha_key[26] = {
    "math","apps","prgm","inv","sin","cos","tan","^","sq",",","(",")","/",
    "log","7","8","9","*","ln","4","5","6","-","sto","1","2"
};

static bool press(const char *name, unsigned hold_ms, unsigned after_ms) {
    for (const keydef_t *k = keys; k->name; k++) {
        if (!strcmp(k->name, name)) {
            emu_keypad_event(k->row, k->col, true);
            run_ms(hold_ms);
            emu_keypad_event(k->row, k->col, false);
            run_ms(after_ms);
            return true;
        }
    }
    fprintf(stderr, "[eclemu] unknown key '%s'\n", name);
    return false;
}

static bool send_progress(void *ctx, int value, int total) {
    struct { bool done; bool fail; } *st = ctx;
    if (!total) { st->fail = true; return false; }
    if (trace_enabled) fprintf(stderr, "[eclemu] transfer %d/%d\n", value, total);
    st->done = (value == total);
    return false;
}

static bool send_files(char **paths, int n) {
    const char **files = NULL;
    int m = 0;
    for (int i = 0; i < n; i++) {
        glob_t g;
        if (glob(paths[i], 0, NULL, &g) == 0) {
            files = realloc(files, ((size_t)m + g.gl_pathc + 1) * sizeof(char *));
            for (size_t j = 0; j < g.gl_pathc; j++) files[m++] = strdup(g.gl_pathv[j]);
            globfree(&g);
        } else {
            fprintf(stderr, "[eclemu] no match: %s\n", paths[i]);
        }
    }
    if (!m) return false;
    struct { bool done; bool fail; } st = { false, false };
    int r = emu_send_variables(files, m, LINK_FILE, send_progress, &st);
    if (r == LINK_ERR) { fprintf(stderr, "[eclemu] send failed\n"); return false; }
    uint64_t waited = 0;
    while (!st.done && !st.fail && waited < 600000) { emu_run(100); emu_ms_total += 100; waited += 100; }
    if (!st.done) { fprintf(stderr, "[eclemu] transfer did not finish\n"); return false; }
    run_ms(1000);
    fprintf(stderr, "[eclemu] sent %d file(s) in %.1f emulated s\n", m, waited / 1000.0);
    return true;
}

/* What the panel shows: rendered by CEmu's LCD model from the current base address, mode and palette
   (so a 1bpp frame elsewhere in VRAM appears as it would on the calculator). */
static void screenshot(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    static uint32_t rgba[320 * 240];
    uint32_t *dat = NULL, *dat_end = NULL;
    emu_set_lcd_ptrs(&dat, &dat_end, 320, 240, lcd.upbase, lcd.control, false);
    emu_lcd_drawmem(rgba, dat, dat_end, lcd.control, 320 * 240);
    fprintf(f, "P6\n320 240\n255\n");
    for (uint32_t i = 0; i < 320 * 240; i++) {
        uint32_t px = rgba[i]; /* CEmu stores B in the low byte */
        uint8_t rgb[3] = { (uint8_t)(px >> 16 & 255), (uint8_t)(px >> 8 & 255), (uint8_t)(px & 255) };
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
    fprintf(stderr, "[eclemu] screenshot -> %s\n", path);
}

static int cmp_self(const void *a, const void *b) {
    const sym_t *x = *(sym_t * const *)a, *y = *(sym_t * const *)b;
    return (x->self < y->self) - (x->self > y->self);
}
static int cmp_incl(const void *a, const void *b) {
    const sym_t *x = *(sym_t * const *)a, *y = *(sym_t * const *)b;
    return (x->incl < y->incl) - (x->incl > y->incl);
}

static void report(FILE *o) {
    double hz = cpu_hz();
    fprintf(o, "==== eclemu report ====\n");
    fprintf(o, "CPU clock: %.1f MHz | emulated time: %.2f s | profiled cycles: %" PRIu64 " (%.2f s)\n",
            hz / 1e6, emu_ms_total / 1000.0, prof_cycles, prof_cycles / hz);
    if (overflow_hit) fprintf(o, "\n%s\n", overflow_report);
    if (reset_hit) fprintf(o, "\nCALCULATOR RESET at cycle %" PRIu64 "\n", reset_cycles);
    if (min_sp != 0xFFFFFF) {
        fprintf(o, "\nStack high-water mark: SP=%06X -> %u of 4096 bytes used (%d bytes %s)\n",
                min_sp, STACK_TOP - min_sp, (int)min_sp - (int)STACK_BOTTOM,
                min_sp >= STACK_BOTTOM ? "to spare" : "OVERFLOW");
        fprintf(o, "Deepest call chain:\n%s", min_sp_chain);
    }

    /* watched symbols */
    bool any = false;
    for (size_t i = 0; i < nsyms; i++) if (syms[i].watched) {
        if (!any) { fprintf(o, "\nWatched symbols (time between successive entries):\n"); any = true; }
        sym_t *y = &syms[i];
        if (y->watch_n)
            fprintf(o, "  %-28s calls=%-6" PRIu64 " avg=%.3f s  min=%.3f s  max=%.3f s\n", y->name, y->calls,
                    y->watch_total / (double)y->watch_n / hz, y->watch_min / hz, y->watch_max / hz);
        else
            fprintf(o, "  %-28s calls=%" PRIu64 "\n", y->name, y->calls);
    }

    if (!prof_cycles) return;
    sym_t **v = malloc(nsyms * sizeof(sym_t *));
    for (size_t i = 0; i < nsyms; i++) v[i] = &syms[i];

    fprintf(o, "\nSelf time (cycles spent in the function body itself):\n");
    fprintf(o, "  %6s  %14s  %10s  %s\n", "%", "cycles", "calls", "function");
    qsort(v, nsyms, sizeof(sym_t *), cmp_self);
    for (size_t i = 0; i < nsyms && i < 30; i++) {
        if (!v[i]->self) break;
        fprintf(o, "  %5.1f%%  %14" PRIu64 "  %10" PRIu64 "  %s%s\n", 100.0 * v[i]->self / prof_cycles, v[i]->self,
                v[i]->calls, v[i]->name, v[i]->addr < 0xD00000 ? "  [ROM]" : "");
    }
    /* unknown ROM buckets */
    uint64_t romsum = 0; for (size_t i = 0; i < sizeof rom_bucket / sizeof *rom_bucket; i++) romsum += rom_bucket[i];
    if (romsum) {
        fprintf(o, "  %5.1f%%  %14" PRIu64 "  %10s  (other OS/boot ROM code; top ranges below)\n", 100.0 * romsum / prof_cycles, romsum, "");
        for (int k = 0; k < 5; k++) {
            size_t best = 0; uint64_t bv = 0;
            for (size_t i = 0; i < sizeof rom_bucket / sizeof *rom_bucket; i++) if (rom_bucket[i] > bv) { bv = rom_bucket[i]; best = i; }
            if (!bv) break;
            fprintf(o, "          %14" PRIu64 "              ROM %06zX-%06zX\n", bv, best << ROM_BUCKET_SHIFT, ((best + 1) << ROM_BUCKET_SHIFT) - 1);
            rom_bucket[best] = 0; /* destructive: report is final */
        }
    }

    fprintf(o, "\nInclusive time (function + everything it calls, %" PRIu64 " stack samples):\n", samples);
    qsort(v, nsyms, sizeof(sym_t *), cmp_incl);
    for (size_t i = 0; i < nsyms && i < 25; i++) {
        if (!v[i]->incl) break;
        fprintf(o, "  %5.1f%%  %14" PRIu64 "  %s\n", 100.0 * v[i]->incl / prof_cycles, v[i]->incl, v[i]->name);
    }
    free(v);
}

static void profile_start(void) {
    for (size_t i = 0; i < nsyms; i++) { syms[i].self = syms[i].incl = 0; }
    memset(rom_bucket, 0, sizeof rom_bucket);
    other_cycles = 0; samples = 0;
    prof_start_cycles = sched_total_cycles();
    last_total = prof_start_cycles;
    next_sample = prof_start_cycles + sample_period;
    profiling = true;
}
static void profile_stop(void) {
    if (profiling) prof_cycles += sched_total_cycles() - prof_start_cycles;
    profiling = false;
}

/* ---------- script ---------- */
static int tokenize(char *line, char **argv, int max) {
    int n = 0;
    char *p = line;
    while (*p && n < max) {
        while (isspace((unsigned char)*p)) p++;
        if (!*p || *p == '#') break;
        argv[n++] = p;
        while (*p && !isspace((unsigned char)*p)) p++;
        if (*p) *p++ = 0;
    }
    return n;
}

static unsigned key_hold = 80, key_gap = 250;

static bool exec_cmd(int argc, char **argv) {
    const char *c = argv[0];
    if (!strcmp(c, "boot")) {
        run_ms(argc > 1 ? strtoull(argv[1], 0, 10) : 4000);
    } else if (!strcmp(c, "send")) {
        return send_files(argv + 1, argc - 1);
    } else if (!strcmp(c, "key") || !strcmp(c, "keys")) {
        for (int i = 1; i < argc; i++) if (!press(argv[i], key_hold, key_gap)) return false;
    } else if (!strcmp(c, "type")) { /* lowercase letters/digits/space via current input mode, no alpha handling */
        for (int i = 1; i < argc; i++) for (char *p = argv[i]; *p; p++) {
            if (*p >= 'a' && *p <= 'z') press(alpha_key[*p - 'a'], key_hold, key_gap);
            else if (*p >= '0' && *p <= '9') { char k[2] = {*p, 0}; press(k, key_hold, key_gap); }
            else if (*p == '+' || *p == '-' || *p == '*' || *p == '/' || *p == '(' || *p == ')') { char k[2] = {*p, 0}; press(k, key_hold, key_gap); }
        }
    } else if (!strcmp(c, "keytiming") && argc >= 3) {
        key_hold = (unsigned)atoi(argv[1]); key_gap = (unsigned)atoi(argv[2]);
    } else if (!strcmp(c, "wait")) {
        run_ms(argc > 1 ? strtoull(argv[1], 0, 10) : 1000);
    } else if (!strcmp(c, "watch")) {
        for (int i = 1; i < argc; i++) {
            long s = sym_by_name(argv[i]);
            if (s < 0) { fprintf(stderr, "[eclemu] no symbol %s\n", argv[i]); continue; }
            syms[s].watched = true;
        }
    } else if (!strcmp(c, "run_until") && argc >= 2) {
        /* run_until <symbol> [entries] [timeout_s] : run until symbol has been entered N more times */
        long s = sym_by_name(argv[1]);
        if (s < 0) { fprintf(stderr, "[eclemu] no symbol %s\n", argv[1]); return false; }
        uint64_t n = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
        double timeout = argc > 3 ? atof(argv[3]) : 3600;
        until_sym = s; until_count = syms[s].calls + n; until_met = false;
        uint64_t start = emu_ms_total;
        while (!until_met && !(overflow_hit && stop_on_overflow) && !reset_hit) {
            emu_run(50); emu_ms_total += 50;
            if ((emu_ms_total - start) / 1000.0 > timeout) { fprintf(stderr, "[eclemu] run_until %s: timeout\n", argv[1]); break; }
        }
        until_sym = -1;
        fprintf(stderr, "[eclemu] run_until %s: %s after %.2f emulated s\n", argv[1],
                until_met ? "reached" : "stopped", (emu_ms_total - start) / 1000.0);
    } else if (!strcmp(c, "profile")) {
        if (argc > 1 && !strcmp(argv[1], "start")) profile_start();
        else if (argc > 1 && !strcmp(argv[1], "stop")) profile_stop();
        else if (argc > 2 && !strcmp(argv[1], "period")) sample_period = strtoull(argv[2], 0, 10);
    } else if (!strcmp(c, "report")) {
        profile_stop();
        FILE *o = argc > 1 ? fopen(argv[1], "w") : stdout;
        report(o ? o : stdout);
        if (o && o != stdout) { fclose(o); fprintf(stderr, "[eclemu] report -> %s\n", argv[1]); }
    } else if (!strcmp(c, "screenshot") && argc > 1) {
        screenshot(argv[1]);
    } else if (!strcmp(c, "backtrace")) {
        char b[3000]; format_chain(cpu.registers.PC, cpu.registers.SPL, b, sizeof b);
        printf("PC=%06X SP=%06X\n%s", cpu.registers.PC, cpu.registers.SPL, b);
    } else if (!strcmp(c, "hash_at") && argc >= 4) {
        /* hash_at <code_symbol> <data_symbol> <outfile> : log FNV-1a of the data
           symbol's bytes every time the code symbol is entered */
        hash_sym = sym_by_name(argv[1]);
        long d = dsym_by_name(argv[2]);
        if (hash_sym < 0 || d < 0) { fprintf(stderr, "[eclemu] hash_at: unknown symbol\n"); return false; }
        hash_addr = dsyms[d].addr; hash_len = dsyms[d].size;
        hash_out = fopen(argv[3], "w");
        fprintf(stderr, "[eclemu] hashing %s (%06X, %u bytes) at each %s\n", dsyms[d].name, hash_addr, hash_len, syms[hash_sym].name);
    } else if (!strcmp(c, "continue_on_overflow")) {
        stop_on_overflow = false;
    } else if (!strcmp(c, "save_state") && argc > 1) {
        emu_save(EMU_DATA_IMAGE, argv[1]);
    } else if (!strcmp(c, "echo")) {
        for (int i = 1; i < argc; i++) printf("%s%s", argv[i], i + 1 < argc ? " " : "\n");
    } else if (!strcmp(c, "exit")) {
        return false;
    } else {
        fprintf(stderr, "[eclemu] unknown command: %s\n", c);
    }
    if (reset_hit) { fprintf(stderr, "[eclemu] stopping: calculator reset\n"); return false; }
    if (overflow_hit && stop_on_overflow) { fprintf(stderr, "[eclemu] stopping: stack overflow\n"); return false; }
    return true;
}

int main(int argc, char **argv) {
    const char *rom = NULL, *symf = NULL, *script = NULL, *state = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rom") && i + 1 < argc) rom = argv[++i];
        else if (!strcmp(argv[i], "--state") && i + 1 < argc) state = argv[++i];
        else if (!strcmp(argv[i], "--syms") && i + 1 < argc) symf = argv[++i];
        else if (!strcmp(argv[i], "--script") && i + 1 < argc) script = argv[++i];
        else if (!strcmp(argv[i], "--trace")) trace_enabled = true;
        else { fprintf(stderr, "usage: eclemu --rom file.rom | --state file.ce  [--syms file] [--script file] [--trace]\n"); return 2; }
    }
    if (!rom && !state) { fprintf(stderr, "need --rom or --state\n"); return 2; }
    if (symf && !load_syms(symf)) return 1;
    if (!symf) { prog_lo = USERMEM; prog_hi = USERMEM + 0x10000; }

    if (state) {
        if (emu_load(EMU_DATA_IMAGE, state) != EMU_STATE_VALID) { fprintf(stderr, "bad state %s\n", state); return 1; }
    } else if (emu_load(EMU_DATA_ROM, rom) != EMU_STATE_VALID) {
        fprintf(stderr, "could not load ROM %s\n", rom); return 1;
    }
    emu_set_run_rate(1000); /* emu_run() argument is in ms */
    cpu_inst_hook = hook;

    FILE *in = script ? fopen(script, "r") : stdin;
    if (!in) { perror(script); return 1; }
    char line[2048];
    clock_t t0 = clock();
    while (fgets(line, sizeof line, in)) {
        char *av[64];
        int ac = tokenize(line, av, 64);
        if (!ac) continue;
        if (trace_enabled) fprintf(stderr, "> %s\n", av[0]);
        if (!exec_cmd(ac, av)) break;
    }
    double wall = (double)(clock() - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "[eclemu] done: %.1f emulated s in %.1f host s (%.1fx real time)\n",
            emu_ms_total / 1000.0, wall, wall > 0 ? emu_ms_total / 1000.0 / wall : 0);
    if (overflow_hit || reset_hit) {
        /* always print a final report on failure */
        profile_stop();
        report(stdout);
        return 3;
    }
    return 0;
}
