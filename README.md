<div align="center">

# ECLIPSE

### Machine learning on a 48 MHz graphing calculator

[Research findings](PROJECT_DISCOVERIES.md) · [Kernel benchmark](experiments/E023_ternary_lut_vs_int8_cycles/summary.md) · [Build instructions](#build-from-scratch-macos-apple-silicon)

<img src="docs/architecture/FFN_OBSERVATORY_3D.svg" width="800" alt="Architecture of the routed feed-forward network observatory">

<sub>The observatory follows activations through the routed feed-forward network.</sub>

</div>

The eZ80 has a 48 MHz clock and no floating-point unit. I built an integer inference stack for it, from a host reference model to calculator kernels, and used the same project to study what a small routed language model retains after quantization.

## A kernel that runs in 442 milliseconds

I compared two implementations of the same 256-input, 640-output ternary layer. Both saw identical weight codes and activations. In CEmu, the assembly multiply kernel finished **5.13× faster** than the plain-C lookup kernel.

![Median emulator time for the same ternary layer in C and eZ80 assembly](experiments/E023_ternary_lut_vs_int8_cycles/figures/layer_median_seconds.png)

| Implementation | Median layer time | Outputs differing from reference |
|---|---:|---:|
| Ternary subset-sum lookup, C | 2,267 ms | 0 |
| INT8 zero-point multiply, eZ80 assembly | 442 ms | 0 |

These are whole-layer measurements on a stand-in calculator ROM. Physical calculator timing is still open. [Benchmark results](experiments/E023_ternary_lut_vs_int8_cycles/summary.md)

## What does the model retain?

On the host, 98.40% of selected feed-forward activations in one teacher-forced sample hit the maximum quantized value. I forced every nonzero activation to that maximum and reran the arithmetic evaluation. The score held at **76/133**, although the number of syntactically valid outputs changed. For this checkpoint and development split, the result points to the identities of the selected neurons as a better target for further study than small differences in their amplitudes. [Measurements and interventions](PROJECT_DISCOVERIES.md)

The calculator code lives in [calc/](calc/), the integer reference in [reference/](reference/), and the training code in [train/](train/). Experiment records distinguish host measurements from emulator runs.

## Inside the execution cost

| Memory access by region | Whole-layer cost model |
|---|---|
| ![Cycles per memory access across regions](experiments/E003_memory_region_access_cost/figures/per_access_cycles_by_region.png) | ![Predicted and measured execution costs](experiments/E009_cost_model_accuracy/figures/predicted_vs_measured.png) |
| [Memory experiment](experiments/E003_memory_region_access_cost/) | [Prediction errors](experiments/E009_cost_model_accuracy/) |

## Build from scratch (macOS, Apple Silicon)

Prerequisites, all outside the repository unless noted:

1. **Python 3.11+.** In the repository root:
   `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. **CE toolchain v15.0** (clang for eZ80), from the `CE-Programming/toolchain` v15.0 release, installed as
   `./CEdev` in the repository root (git-ignored). Put its binaries on the path:
   `export PATH="$PWD/CEdev/bin:$PATH"`.
3. **Stand-in ROM** at `eclipse_private/calculator.rom` (git-ignored, provided by you, never copied into git).
4. **cemu-headless**: `tools/eclipse_cemu_runner/build_cemu_headless.sh` clones CEmu at the pinned commit into
   `third_party/CEmu` (git-ignored), applies the dump-ram patch, and builds `cemu-headless`.

Check the host side:

    make -C tests fast        # lint and host tests, no emulator needed

## Reproduce the ternary LUT vs INT8 layer comparison (E023, `[CEmu-standin-rom]`)

Run every host command from the repository root with `PYTHONPATH` set to it (the scripts import `reference/` and
`tools/` by package name), and with `CEdev/bin` on the path for the `make` steps:

    export PATH="$PWD/CEdev/bin:$PATH"
    PYTHONPATH=$PWD .venv/bin/python calc/infer_stage2_ternary_ops/make_stage2_ternary_ops_appvars.py   # writes build/P5-T01.3.2
    PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/source/make_same_layer_appvars.py   # writes build/P6-T02.1
    make -C calc/infer_stage2_ternary_ops         # bin/S2LUTOP.8xp
    make -C calc/infer_zero_point_mlt_layer       # bin/ZPMLT.8xp
    PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/source/measure_lut_and_mlt_layers_in_cemu.py
    PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/analysis.py

The first generator reads the tracked `golden/stage2_ops`. Both generators need CEdev's `convbin` on the path.
The measurement needs `third_party/CEmu/tests/autotester/cemu-headless` (step 4 above) and the stand-in ROM (step 3).

Each other experiment has its own `README.md` with its exact commands: see `experiments/*/README.md`.
# ECLIPSE

**Integer neural inference and model interpretability on a TI-84 Plus CE target**

The eZ80 has a 48 MHz clock and no floating-point unit. I built an integer inference stack for it, from a host reference model to calculator kernels, and used the same project to study what a small routed language model retains after quantization.

## A kernel that runs in 442 milliseconds

I compared two implementations of the same 256-input, 640-output ternary layer. Both saw identical weight codes and activations. In CEmu, the assembly multiply kernel finished **5.13× faster** than the plain-C lookup kernel.

![Median emulator time for the same ternary layer in C and eZ80 assembly](experiments/E023_ternary_lut_vs_int8_cycles/figures/layer_median_seconds.png)

| Implementation | Median layer time | Outputs differing from reference |
|---|---:|---:|
| Ternary subset-sum lookup, C | 2,267 ms | 0 |
| INT8 zero-point multiply, eZ80 assembly | 442 ms | 0 |

These are whole-layer measurements on a stand-in calculator ROM. Physical calculator timing is still open. [Benchmark results](experiments/E023_ternary_lut_vs_int8_cycles/summary.md)

## What does the model retain?

On the host, 98.40% of selected feed-forward activations in one teacher-forced sample hit the maximum quantized value. I forced every nonzero activation to that maximum and reran the arithmetic evaluation. The score held at **76/133**, although the number of syntactically valid outputs changed. For this checkpoint and development split, the result points to the identities of the selected neurons as a better target for further study than small differences in their amplitudes. [Measurements and interventions](PROJECT_DISCOVERIES.md)

The calculator code lives in [calc/](calc/), the integer reference in [reference/](reference/), and the training code in [train/](train/). Experiment records distinguish host measurements from emulator runs.

## Build from scratch (macOS, Apple Silicon)

Prerequisites, all outside the repository unless noted:

1. **Python 3.11+.** In the repository root:
   `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. **CE toolchain v15.0** (clang for eZ80), from the `CE-Programming/toolchain` v15.0 release, installed as
   `./CEdev` in the repository root (git-ignored). Put its binaries on the path:
   `export PATH="$PWD/CEdev/bin:$PATH"`.
3. **Stand-in ROM** at `eclipse_private/calculator.rom` (git-ignored, provided by you, never copied into git).
4. **cemu-headless**: `tools/eclipse_cemu_runner/build_cemu_headless.sh` clones CEmu at the pinned commit into
   `third_party/CEmu` (git-ignored), applies the dump-ram patch, and builds `cemu-headless`.

Check the host side:

    make -C tests fast        # lint and host tests, no emulator needed

## Reproduce the ternary LUT vs INT8 layer comparison (E023, `[CEmu-standin-rom]`)

Run every host command from the repository root with `PYTHONPATH` set to it (the scripts import `reference/` and
`tools/` by package name), and with `CEdev/bin` on the path for the `make` steps:

    export PATH="$PWD/CEdev/bin:$PATH"
    PYTHONPATH=$PWD .venv/bin/python calc/infer_stage2_ternary_ops/make_stage2_ternary_ops_appvars.py   # writes build/P5-T01.3.2
    PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/source/make_same_layer_appvars.py   # writes build/P6-T02.1
    make -C calc/infer_stage2_ternary_ops         # bin/S2LUTOP.8xp
    make -C calc/infer_zero_point_mlt_layer       # bin/ZPMLT.8xp
    PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/source/measure_lut_and_mlt_layers_in_cemu.py
    PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/analysis.py

The first generator reads the tracked `golden/stage2_ops`. Both generators need CEdev's `convbin` on the path.
The measurement needs `third_party/CEmu/tests/autotester/cemu-headless` (step 4 above) and the stand-in ROM (step 3).

Each other experiment has its own `README.md` with its exact commands: see `experiments/*/README.md`.
