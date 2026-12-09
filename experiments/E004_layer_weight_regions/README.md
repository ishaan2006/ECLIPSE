# E004: weights in RAM vs VRAM vs archived flash for one full layer

Status: done in CEmu on the stand-in ROM. Label of all numbers: `[CEmu-standin-rom]`. Not device numbers
(the human's calculator is TI-84 Plus CE Python on OS 5.8.5; device run not possible now).

Question and predictions: `hypothesis.md` (written and committed before the build).

Setup: `calc/bench_layer_weight_regions` (program BENCHLAY). One dense int8 layer: 256 inputs, 64 outputs,
16384 int8 weights, uint8 activations in RAM. Weights are copied into static RAM and into VRAM (0xD40000) before
timing; the archived copy is AppVar `ECLAY` (16384 bytes, convbin -r). Timed kernel: plain C, same loop for all
placements; each placement records 31 samples, median and min/max (shared protocol, overhead subtracted).
Output checksum over the 64 24-bit accumulators, checked against the host oracle `reference/dense_layer_int8_checksum.py`.

Reproduce (from the repository root):

    export PATH="$PWD/CEdev/bin:$PATH"
    make -C calc/bench_layer_weight_regions
    .venv/bin/python experiments/E004_layer_weight_regions/source/make_archive_appvar_for_layer_test.py
    for n in 1 2 3; do .venv/bin/python -m tools.run_calculator_program_in_cemu --rom eclipse_private/calculator.rom \
        --send-archive build/E004/ECLAY.8xv --send calc/bench_layer_weight_regions/bin/BENCHLAY.8xp \
        --launch-keys "prgm,delay:300,down,delay:300,enter,delay:300,enter" --rom-label CEmu-standin-rom \
        --max-emulated-ms 600000 --work-dir build/cemu_runs/e004 \
        --json-out experiments/E004_layer_weight_regions/raw/run$n.json; done
    .venv/bin/python experiments/E004_layer_weight_regions/analysis.py

Results: `results.csv`, `summary.md`, `figures/layer_cycles_by_weight_region.png`. Conclusions: `conclusions.md`.
Raw runs: `raw/run1.json` to `run3.json`.
