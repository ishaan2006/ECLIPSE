"""Deterministic offline fixture for the FFN Observatory quickstart (no real checkpoint, no corpus, no tokenizer).

    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.quickstart_fixture --output-directory DIR

Writes into a NEW directory DIR (refused if it exists):
  config.json            tiny Stage 3 architecture (vocab 32, width 16, 2 layers)
  state_a.pt, state_b.pt two seeded state dicts with the same config (state_b is the second run for `compare`)
  records.jsonl          three synthetic token-ID records (sample_id, token_ids)
  input_provenance.json  explicit external token IDs; the vocabulary is synthetic, not a tokenizer
  fixture_summary.json   SHA-256 of every file above, so a reader can confirm what was built

Every result computed from this fixture is labelled [host]. The weights are random by design: the fixture exercises the
plumbing (collect, persist, verify, inspect, serve, compare, bundle, reopen). It says nothing about model quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from train.stage3_model import Stage3Config, Stage3LanguageModel

FIXTURE_SEEDS = {"state_a.pt": 5, "state_b.pt": 6}
FIXTURE_RECORDS = (
    {"sample_id": "alpha", "token_ids": [1, 2, 3, 4, 5]},
    {"sample_id": "beta", "token_ids": [9, 8, 7], "group": "short"},
    {"sample_id": "gamma", "token_ids": [0, 31, 15, 15, 2, 6, 6]},
)


def fixture_config() -> Stage3Config:
    return Stage3Config(
        vocab_size=32,
        width=16,
        num_layers=2,
        layer_types=("mingru", "attn"),
        kv_dim=8,
        expert_hidden=16,
        expert_count=2,
        top_k_mask=4,
        shared_anchor_units=4,
        class_factored_head=False,
        qat=True,
        max_seq_len=16,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(output_directory: Path) -> dict:
    """Create the fixture files in a new directory and return the summary document."""
    if output_directory.exists():
        raise FileExistsError(f"fixture directory already exists; choose a new path: {output_directory}")
    output_directory.mkdir(parents=True)
    config = fixture_config()
    config_path = output_directory / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
    for checkpoint_name, seed in FIXTURE_SEEDS.items():
        torch.manual_seed(seed)
        model = Stage3LanguageModel(config)
        torch.save(model.state_dict(), output_directory / checkpoint_name)
    records_path = output_directory / "records.jsonl"
    records_path.write_text("".join(json.dumps(record) + "\n" for record in FIXTURE_RECORDS), encoding="utf-8")
    provenance_path = output_directory / "input_provenance.json"
    provenance_path.write_text(
        json.dumps({"external_token_ids": True,
                    "vocabulary_provenance": "synthetic quickstart fixture vocabulary (not a tokenizer)"},
                   sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    files = ["config.json", *FIXTURE_SEEDS, "records.jsonl", "input_provenance.json"]
    summary = {
        "label": "[host]",
        "fixture": "quickstart-offline",
        "files": {name: {"sha256": _sha256_file(output_directory / name)} for name in files},
    }
    (output_directory / "fixture_summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n",
                                                          encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.ffn_observatory.quickstart_fixture",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--output-directory", required=True, type=Path, help="new directory; existing paths are refused")
    arguments = parser.parse_args(argv)
    try:
        summary = write_fixture(arguments.output_directory)
    except (FileExistsError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"fixture ready label=[host] output={arguments.output_directory} files={len(summary['files'])} "
          f"config_sha256={summary['files']['config.json']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
