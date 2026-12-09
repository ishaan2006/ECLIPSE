"""P4-T03.1: toy OpenEvolve run against the local Ollama server. Host only, free local model.

Evolves a Python function that must return the sum of 1..n for the test inputs. It proves that the
OpenEvolve install, the Ollama OpenAI-compatible endpoint and the evaluator contract work end to end.
It does not touch the calculator and does not change any calculator result.

Usage (Ollama must be running; OLLAMA_HOST=127.0.0.1:11435 on this Mac):
    .venv/bin/python tools/openevolve_toy_check.py --output-dir build/P4-T03.1/toy --iterations 3
"""

import argparse
import sys
from pathlib import Path

from openevolve import run_evolution
from openevolve.config import Config, LLMModelConfig

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OLLAMA_OPENAI_COMPATIBLE_BASE_URL = "http://127.0.0.1:11435/v1"
LOCAL_MODEL_NAME = "qwen2.5-coder:7b"

INITIAL_PROGRAM_SOURCE = '''\
# EVOLVE-BLOCK-START
def sum_of_one_to_n(number_n):
    return 0
# EVOLVE-BLOCK-END
'''

EVALUATOR_SOURCE = '''\
def evaluate(program_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    test_inputs = [1, 2, 5, 10]
    correct = 0
    for test_input in test_inputs:
        try:
            if module.sum_of_one_to_n(test_input) == test_input * (test_input + 1) // 2:
                correct += 1
        except Exception:
            pass
    fraction_correct = correct / len(test_inputs)
    return {"combined_score": fraction_correct}
'''


def build_local_ollama_config() -> Config:
    config = Config()
    config.max_iterations = 3
    local_model = LLMModelConfig(
        name=LOCAL_MODEL_NAME,
        api_base=OLLAMA_OPENAI_COMPATIBLE_BASE_URL,
        api_key="ollama",
        temperature=0.7,
        max_tokens=1024,
        timeout=600,
    )
    config.llm.models = [local_model]
    config.llm.evaluator_models = [local_model]
    return config


def main() -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--output-dir", required=True, type=Path)
    argument_parser.add_argument("--iterations", type=int, default=3)
    arguments = argument_parser.parse_args()

    output_directory = arguments.output_dir
    output_directory.mkdir(parents=True, exist_ok=True)
    initial_program_path = output_directory / "initial_program.py"
    evaluator_path = output_directory / "evaluator.py"
    initial_program_path.write_text(INITIAL_PROGRAM_SOURCE)
    evaluator_path.write_text(EVALUATOR_SOURCE)

    result = run_evolution(
        initial_program=initial_program_path,
        evaluator=evaluator_path,
        config=build_local_ollama_config(),
        iterations=arguments.iterations,
        output_dir=str(output_directory / "run"),
        cleanup=False,
    )
    print(f"best_score={result.best_score} iterations={arguments.iterations}")
    print(f"best_code:\n{result.best_code}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
