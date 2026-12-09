import json
from pathlib import Path

import pytest

from reference.float_llama_reference import generate_greedy_token_ids_float
from reference.integer_llama_reference import generate_greedy_token_ids_integer
from reference.llama2c_checkpoint_reader import read_llama2c_checkpoint

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = REPOSITORY_ROOT / "third_party/tinyllamas/stories260K.bin"
GOLDEN = REPOSITORY_ROOT / "tests/golden/stories260k_integer_greedy_tokens.json"

pytestmark = pytest.mark.skipif(not CHECKPOINT.exists(), reason="run P0-T05 first to download stories260K")


@pytest.fixture(scope="module")
def loaded():
    return read_llama2c_checkpoint(CHECKPOINT)


def test_first_twenty_integer_tokens_match_float(loaded):
    config, tensors = loaded
    float_tokens = generate_greedy_token_ids_float(config, tensors, 20)
    integer_tokens, _ = generate_greedy_token_ids_integer(config, tensors, 20)
    assert integer_tokens == float_tokens


def test_integer_tokens_equal_frozen_golden_vector(loaded):
    config, tensors = loaded
    golden = json.loads(GOLDEN.read_text())["token_ids"]
    integer_tokens, model = generate_greedy_token_ids_integer(config, tensors, len(golden))
    assert integer_tokens == golden
    assert model.saturated_kv_cache_writes == 0
