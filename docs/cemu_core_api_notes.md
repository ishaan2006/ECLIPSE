# CEmu core and headless API notes

Pinned source: `third_party/CEmu` at commit `430510c539cce0886b60fd51c8ff1b8d0709c2f9` (cloned 2026-11-10).
Every name below was copied from the source at that commit (paths relative to `third_party/CEmu`).

## Headless control protocol (what the runner uses)

`tests/autotester/headless_cli.cpp` and `tests/autotester/headless_protocol.md`. One command per stdin line, one
`OK ...` or `ERR ...` line on stdout. Build with `make -C tests/autotester -j8 cemu-headless`.

| Command | Implementation | Use in ECLIPSE |
| --- | --- | --- |
| `run <ms>` | `headless_cli.cpp` calls `cemucore::emu_run(milliseconds)` | advance emulated time |
| `key <name> [hold-ms]`, `keys <sequence>` | `autotester::keyCoordForName`, `runKeySequence` (`autotester.cpp:157`) | press PRGM, arrows, ENTER |
| `send-file [ram\|archive\|auto] <path>` | `cemucore::emu_send_variables` (`core/link.h:15`) | install a `.8xp` into RAM |
| `screenshot <bmp>` | `writeScreenshot` -> `cemucore::emu_lcd_drawframe` (`core/lcd.h:99`) | timeout diagnostics |
| `save-state <path>` | `cemucore::emu_save(EMU_DATA_IMAGE, path)` (`core/emu.h:29`) | future jailbroken state (H003) |
| `dump-ram <path>` | **ECLIPSE patch** `tools/eclipse_cemu_runner/patches/0001-headless-dump-ram.patch` | writes 0x65800 bytes from RAM 0xD00000 |
| `status` | device, revision, python flag, run rate | provenance |

## Core functions used by the patch

- `mem.ram.block` (`core/mem.h:60-68`): `ram_chip_t { uint8_t *block; }`, `extern mem_state_t mem;`.
  Allocated `calloc(SIZE_RAM, 1)` in `core/mem.c:41`. Address mapping in `core/mem.c:728-730`:
  `ramAddr = addr & 0x7FFFF`, valid below `0x65800`, so `block[0]` is address `0xD00000`.
- Alternative read paths (not used): `phys_mem_ptr` and `virt_mem_dup` (`core/mem.h:76`, `:78`), `mem_peek_byte` (`core/mem.h:81`).

## Emulator control

- `emu_run(uint64_t ticks)` (`core/emu.h:30`): core loop. Ticks are interpreted through the run rate.
- `emu_set_run_rate(uint32_t rate)` (`core/emu.h:31`): default run rate 1000 ticks per second (`status` reports it).
- `emu_keypad_event(unsigned row, unsigned col, bool press)` (`core/keypad.h:58`).
- `emu_load` / `emu_save` (`core/emu.h:28-29`).

## Clock facts

- Emulated time is set by `run <ms>`. The headless frontend does not expose a total cycle counter.
  `cpu_state_t` has `uint32_t seconds, cycles, eiDelay, next;` (`core/cpu.h:82`). Reading `cpu.cycles` directly
  is not yet verified as a total-cycle count; P1-T03 must check this before using it as a cross-check.

## Things that are NOT in the protocol (do not assume they exist)

- No RAM dump command before ECLIPSE's patch.
- No per-instruction trace or breakpoint from the headless frontend (the debugger needs `DEBUG_SUPPORT=1`).
- No cycle-accurate host timing: the schedule runs in emulated time, so results are deterministic per run.
