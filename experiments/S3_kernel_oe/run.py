"""Run five OpenEvolve iterations per Stage 3 kernel."""
import argparse
import asyncio
import json
import os
import tempfile

from codex_cli import CodexCLI
from evaluator import HERE, RUN, TARGETS, measure, seed
from openevolve import OpenEvolve
from openevolve.config import Config, LLMModelConfig


async def run(target):
    name = TARGETS[target]
    directory = RUN / name
    directory.mkdir(parents=True, exist_ok=True)
    initial = directory / "initial.c"
    initial.write_text(seed())
    baseline = measure(seed(), target)
    if baseline["mismatches"] or baseline["median"] <= 0:
        raise ValueError(f"{name} baseline failed: {baseline}")
    (directory / "baseline.json").write_text(json.dumps(baseline, indent=2))
    print(f"{name} seed {baseline}", flush=True)
    os.environ["S3_OE_TARGET"] = str(target)
    config = Config()
    config.max_iterations = 5
    config.checkpoint_interval = 1
    config.language = "c"
    config.file_suffix = ".c"
    config.max_code_length = 40000
    config.database.num_islands = 1
    config.database.population_size = 12
    config.evaluator.parallel_evaluations = 1
    config.evaluator.cascade_evaluation = False
    config.evaluator.max_retries = 0
    config.evaluator.timeout = 120
    config.prompt.include_artifacts = True
    config.prompt.num_top_programs = 1
    config.prompt.num_diverse_programs = 0
    model = LLMModelConfig(name="gpt-6.2-sol", init_client=CodexCLI,
                           reasoning_effort="low", timeout=180, weight=1.0)
    config.llm.models = [model]
    config.llm.evaluator_models = [model]
    config.prompt.system_message = f"""
Optimize {name} for fewer measured eZ80 cycles. ADL mode, 24-bit int,
CEdev clang -Oz, TI-84 Plus CE. The program is two production source files
joined by the stage3_archive_loader.c separator. You may propose changes
in either file, including surrounding code relevant to this target.
Preserve the separator, public ABI, eZ80 interrupt and register preservation,
all inputs and outputs, and existing behavior of other functions. The
fixed evaluator compiles and compares outputs to an independent Python
integer oracle in headless CEmu. The baseline is {baseline['median']} cycles.
Dot widths include 32, 64, 128 and 256 inputs. Decode uses arbitrary aligned
16-byte lookup tables, low nibble first, with output and sum both checked.
The row test includes packed INT4, raw INT8 and an archive chunk crossing.
Focus on changes that actually reduce the target path's runtime. Use valid
eZ80 instructions and unique SEARCH blocks with exact spacing. Return the
requested OpenEvolve diff in your final reply. Do not edit files directly.
"""
    driver = OpenEvolve(str(initial), str(HERE / "evaluator.py"), config,
                        output_dir=str(directory / "openevolve"))
    best = await driver.run(iterations=5)
    print(f"{name} best {best.metrics}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="*", type=int, choices=range(len(TARGETS)))
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(RUN)
    tempfile.tempdir = str(RUN)
    for target in args.target:
        asyncio.run(run(target))


if __name__ == "__main__":
    main()
