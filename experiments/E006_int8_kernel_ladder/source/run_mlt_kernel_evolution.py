"""E006 rung 4 (P4-T03.3): OpenEvolve search over the MLT dot-product kernel, local model only.

The starting program is the rung 3 seed (calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s) with evolve-block markers
around the function body, generated at run time. Each candidate is scored by evaluate_mlt_candidate_in_cemu.py
(bit-exact on 1000 images in headless CEmu, fitness = seed cycles / candidate cycles).

Model: qwen2.5-coder:7b through the local Ollama server (OpenAI-compatible endpoint). Free, no paid API.
Outputs: build/P4-T03.3/ (run database, candidate_metrics.jsonl). Accepted candidates are copied into
experiments/E006_int8_kernel_ladder/raw/rung4_candidates/ by a separate step once the run has finished.
"""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from openevolve import run_evolution
from openevolve.config import Config, LLMModelConfig

SEED_KERNEL_ASSEMBLY_PATH = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s"
EVALUATOR_PATH = REPOSITORY_ROOT / "experiments/E006_int8_kernel_ladder/source/evaluate_mlt_candidate_in_cemu.py"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P4-T03.3"
OLLAMA_OPENAI_COMPATIBLE_BASE_URL = "http://127.0.0.1:11435/v1"
LOCAL_MODEL_NAME = "qwen2.5-coder:7b"
FUNCTION_ENTRY_LABEL = "_dot_row_mlt_sum:"
FUNCTION_EXIT_INSTRUCTION = "ret"


def wrap_function_body_in_evolve_block(seed_source_text):
    """Insert '; EVOLVE-BLOCK-START' after the entry label and '; EVOLVE-BLOCK-END' after the last ret."""
    lines = seed_source_text.splitlines()
    entry_indices = [index for index, line in enumerate(lines) if line.strip() == FUNCTION_ENTRY_LABEL]
    exit_indices = [index for index, line in enumerate(lines) if line.strip() == FUNCTION_EXIT_INSTRUCTION]
    if len(entry_indices) != 1 or len(exit_indices) != 1:
        raise ValueError(f"expected one entry label and one ret, found {len(entry_indices)} and {len(exit_indices)}")
    wrapped_lines = (
        lines[: entry_indices[0] + 1]
        + ["; EVOLVE-BLOCK-START"]
        + lines[entry_indices[0] + 1 : exit_indices[0] + 1]
        + ["; EVOLVE-BLOCK-END"]
        + lines[exit_indices[0] + 1 :]
    )
    return "\n".join(wrapped_lines) + "\n"


def build_local_model_config(maximum_tokens):
    config = Config()
    config.max_iterations = 30
    config.evaluator.timeout = 300
    config.file_suffix = ".s"
    config.language = "asm"
    config.diff_based_evolution = False
    config.database.num_islands = 1
    config.database.population_size = 20
    local_model = LLMModelConfig(
        name=LOCAL_MODEL_NAME,
        api_base=OLLAMA_OPENAI_COMPATIBLE_BASE_URL,
        api_key="ollama",
        temperature=0.8,
        max_tokens=maximum_tokens,
        timeout=600,
    )
    config.llm.models = [local_model]
    config.llm.evaluator_models = [local_model]
    return config


def main(argument_list=None):
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--iterations", type=int, default=30)
    arguments = argument_parser.parse_args(argument_list)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    initial_program_path = OUTPUT_DIRECTORY / "initial_dot_row_mlt_with_evolve_block.s"
    seed_source_text = SEED_KERNEL_ASSEMBLY_PATH.read_text()
    initial_program_path.write_text(wrap_function_body_in_evolve_block(seed_source_text))

    config = build_local_model_config(maximum_tokens=1500)
    config.max_iterations = arguments.iterations
    result = run_evolution(
        initial_program=initial_program_path,
        evaluator=EVALUATOR_PATH,
        config=config,
        iterations=arguments.iterations,
        output_dir=str(OUTPUT_DIRECTORY / "openevolve_run"),
        cleanup=False,
    )
    print(f"best_combined_score={result.best_score}")
    print(result.best_code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
