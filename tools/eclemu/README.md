# eclemu: headless CEmu test harness for ECLCHAT

`eclemu` runs the real TI-84 Plus CE OS (your ROM or a CEmu saved state) on the
CEmu core, with no GUI, and adds debugging features aimed at ECLCHAT:

- script-driven runs: boot, send files, press keys, wait, run until a function is entered
- crash detection: stack overflow (SP below the 4 KB C stack), calculator reset, and
  CEmu's own stack-limit NMI message
- stack high-water mark with the call chain that reached it
- cycle profiler: self cycles per function (program and ROM libcalls) and
  inclusive cycles from periodic stack walks
- per-call timing of watched functions (`stage3_model_step` = one token)
- `hash_at`: FNV-1a hash of a data symbol (e.g. `gen_logits`) at every entry to a
  function, to prove an optimization is bit-exact
- LCD screenshots (PPM) rendered by CEmu's LCD model (base address, bit depth and palette as the panel shows them)

It runs about 4 to 6 times faster than a real calculator (one emulated token of the
original build took 68 host seconds instead of 6 real minutes).

## Build

eclemu needs a CEmu source tree whose saved-state format matches your CEmu app.
`eclipse_private/cemu_state_headless_artifice.ce` is state version `0xCECE001C`, which is CEmu commit `2fc2cc9f`
(the parent of `9d8c1554`, which moved to `0xCECE001D`).

```sh
git clone https://github.com/CE-Programming/CEmu.git ../../third_party/CEmu-eclemu
git -C ../../third_party/CEmu-eclemu checkout 2fc2cc9f
git -C ../../third_party/CEmu-eclemu submodule update --init --recursive
git -C ../../third_party/CEmu-eclemu apply "$PWD/cpu_inst_hook.patch"   # adds the per-instruction hook
make -C ../../third_party/CEmu-eclemu/core lib   # its own CFLAGS carry the ARM include paths
make CEMU=../../third_party/CEmu-eclemu
```

If you only boot from a ROM (`--rom`), any CEmu version works.
In that case, patch `gui_handle_reset` in eclemu.c to match that version's `emu.h`.

## Symbols

```sh
python3 map2syms.py ../../calc/infer_stage3_chat/bin/ECLCHAT.map \
                    ../../calc/infer_stage3_chat/bin/ECLCHAT.obj > ECLCHAT.syms
```

This uses the linker map (which includes static functions that `nm` misses after
LTO) plus data symbols (`gen_logits`, `s_residual`, ...) for `hash_at`.

## Run

```sh
./eclemu --state base.ce --syms ECLCHAT.syms --script examples/one_token.txt
./eclemu --rom calculator.rom --syms ECLCHAT.syms --script my_script.txt --trace
```

Exit code 3 means a crash (stack overflow or reset); a report is printed.

## Script commands

| Command | Meaning |
|---|---|
| `boot [ms]` | run the emulator (default 4000 ms) |
| `send <files/globs...>` | transfer .8xp/.8xv/.8ek files (archive flag honoured) |
| `key <k1> <k2> ...` | press keys (`enter`, `clear`, `prgm`, `y=`, `2nd`, `mode`, `alpha`, `up`, `0`-`9`, ...) |
| `keytiming <hold_ms> <gap_ms>` | key press timing (default 80 / 250) |
| `wait <ms>` | run for a while |
| `watch <sym...>` | time between successive entries of each symbol |
| `run_until <sym> [n] [timeout_s]` | run until `sym` has been entered `n` more times |
| `profile start` / `profile stop` / `profile period <cycles>` | cycle profiler |
| `hash_at <code_sym> <data_sym> <file>` | log a hash of `data_sym` at each `code_sym` entry |
| `report [file]` | profile + stack + watch report |
| `screenshot <file.ppm>` | LCD dump |
| `backtrace` | current call chain |
| `save_state <file.ce>` | save a CEmu state (load later with `--state`) |
| `continue_on_overflow` | keep running after a stack overflow |

## Launching ECLCHAT on OS 5.8.2

The ROM dump alone has no Inequalz app, so start from a CEmu state that already has
the arTIfiCE shell (`A`) archived, e.g. a copy of the state CEmu saves under
`~/Library/Preferences/cemu-dev/CEmu/`. Then:

```
key on
send ECLCHAT.8xp bundle/S3*.8xv
key clear prgm enter enter     # prgm -> A -> arTIfiCE shell
wait 4000
key enter                      # run ECLCHAT from the shell
wait 6000
```

## Notes

- Stack overflow detection only looks at SP values within 2 KB below the stack.
  Some toolchain helpers (`__lldvrmu.hijack`) point SP at static data on purpose.
- Self time for ROM code without a libcall entry point is shown as ROM address ranges.
- eclemu links the CEmu core, so it is GPLv3 like CEmu.
