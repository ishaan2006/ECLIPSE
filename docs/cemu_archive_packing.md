# CEmu archive packing: what limits send-file archive (E026)

Labels: [CEmu-standin-rom] for every measured value. Source references are to third_party/CEmu at the commit in
docs/third_party_versions.md.

## What the source shows
- `send-file archive` in the headless harness calls `cemucore::emu_send_variables(..., LINK_ARCH, ...)`
  (tests/autotester/headless_cli.cpp:165-182). It is a USB-style transfer to the emulated TI-OS. The file is accepted
  when the progress callback reports `value == total` (headless_cli.cpp:153-162); a callback with `total <= 0` is a
  failure, and a transfer that never finishes within 60 s is a failure (headless_cli.cpp:175-178).
- The emulator side hands the file to `usb_plug_device` (core/link.c:51 and core/link.c:77). Nothing in core/ chooses
  where an archived variable is written. The placement is done by the TI-OS ROM in the emulated flash.
- The emulated flash is divided into 64 KB sectors: `SIZE_FLASH_SECTOR_64K 0x10000` (core/mem.h:17) and
  `NUM_SECTORS_MAX = SIZE_FLASH_MAX_PAR / SIZE_FLASH_SECTOR_64K` (core/mem.h:18). Erase works per sector
  (core/mem.c:181-183 counts sectors, core/mem.c:231-247 erases one).

So the limit is not in the emulator code that handles the transfer. It is the ROM's placement, and the source does not
say how the ROM places files. The rule below comes from measurement.

## Measured rule (E026, sector rule, next-fit)
- Flash for archive variables is 42 usable 64 KB sectors on this stand-in ROM (42 x 65,536 = 2,752,512 bytes, close to
  the E001 free figure of 2,751,866).
- An archived .8xv must lie entirely inside one sector. Files are placed in send order into the current sector. When
  the next file does not fit in the rest of that sector, placement moves to a new sector and the tail is lost.
- Evidence (experiments/E026_archive_sector_rule):
  - Series A, 33,948-byte .8xv files: 42 accepted, refusal at file 43 (sector rule predicted 42; total rule 81).
  - Series B, 17,052-byte .8xv files: 126 accepted, refusal at file 127 (sector rule predicted 126; total rule 161).
  - E025: name order accepted 52 files (2,075,120 bytes) and refused the 53rd; ascending order accepted 54 files
    (1,557,724 bytes) and refused the 55th. The sector model reproduces both refusals with the .8xv sizes as recorded.

## What this means for the Stage 2 mix
- The 83-file INT8 mix (P4-T11.4.2) needs 66 sectors in name order and cannot load in 42 (analysis.py output).
- Total bytes are not the limit. Any set must be packed into at most 42 sectors in send order, with each .8xv
  inside one sector. Send order matters: E025's ascending-size order was refused earlier in bytes (1.56 MB) than
  name order (2.08 MB), so for loads the order must be the one the model checks.
- The archive budget is a sector count, not a byte count. Use `count_sectors_next_fit` in
  experiments/E026_archive_sector_rule/source/analysis.py to check a set before sending it.

## Not measured
- Whether the ROM would reuse a partly filled sector after a deletion or garbage collection.
- Whether first-fit placement (fill any earlier sector) would accept more files: E025 says no for name order and
  ascending order, but no run tried first-fit explicitly.
- The device (OS 5.8.5) may place files differently. This is a [CEmu-standin-rom] result only; device behaviour is open
  for the human queue (H011 check).
