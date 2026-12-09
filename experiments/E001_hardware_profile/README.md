# E001: hardware profile of the emulated calculator (stand-in ROM)

Status: done in CEmu on the stand-in ROM. Device run: not done (P1-T05, the physical calculator is not available).
Label: `[CEmu-standin-rom]`. These describe the stand-in ROM, NOT the human's TI-84 Plus CE Python on OS 5.8.5.

Type: descriptive measurement. No comparison is predicted, so there is no hypothesis step.

Question: what does the OS report about this calculator (OS and bootcode version, hardware fields, language, free user
RAM, free archive)?

Setup: `calc/bench_hardware_profile` (program HWPROF). It reads `os_GetSystemInfo()` (fields in CEdev/include/ti/info.h),
`os_MemChk()` for free RAM, and `os_ArcChk()` followed by `os_TempFreeArc` for free archive (CEdev/include/ti/vars.h).
It writes nothing to RAM outside the result block and nothing to flash.

Reproduce (from the repository root):

    export PATH="$PWD/CEdev/bin:$PATH"
    make -C calc/bench_hardware_profile
    .venv/bin/python -m tools.run_calculator_program_in_cemu --rom eclipse_private/calculator.rom \
        --send calc/bench_hardware_profile/bin/HWPROF.8xp \
        --launch-keys "prgm,delay:300,down,delay:300,enter,delay:300,enter" --rom-label CEmu-standin-rom \
        --json-out experiments/E001_hardware_profile/raw/run1.json

Results (two runs, identical): `results.csv`. Raw runs: `raw/`.

| field | value | meaning |
| --- | --- | --- |
| os_major.minor.revision.build | 5.3.0.37 | OS string in the ROM (5.3.0.0037) |
| boot_major.minor.revision.build | 5.1.5.14 | bootcode (matches the CEmu boot log, 5.1.5.0014) |
| hw_version | 7 | "7 on both CE" per info.h |
| hw_type, hw_type2 | 0, 9 | TI-84+CE per info.h |
| language | 265 (0x109) | English per info.h |
| free_ram_bytes | 150478 | free user RAM at launch |
| free_arc_bytes | 2751866 | free archive at launch (about 2.75 MB) |
