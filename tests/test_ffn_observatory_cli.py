"""CLI contract tests for the offline Observatory workflow."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from tools.ffn_observatory.__main__ import main
from tools.ffn_observatory.runner import collect_stage3_run
from tools.ffn_observatory.storage import RunStore
from tools.ffn_observatory.verify import verify_run
from train.stage3_model import Stage3Config, Stage3LanguageModel


def _fixture(root: Path) -> tuple[Path, Path, Path, Path]:
    config = Stage3Config(vocab_size=16, width=8, num_layers=1, layer_types=("mingru",), kv_dim=4,
                          expert_hidden=8, expert_count=2, top_k_mask=2, shared_anchor_units=2,
                          class_factored_head=False, qat=True, max_seq_len=8)
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    torch.manual_seed(3)
    model = Stage3LanguageModel(config).eval()
    checkpoint = root / "weights.pt"
    torch.save(model.state_dict(), checkpoint)
    input_path = root / "input.jsonl"
    input_path.write_text("\n".join(json.dumps(row) for row in [
        {"sample_id": "a", "token_ids": [1, 2, 3]},
        {"sample_id": "b", "token_ids": [4, 5]},
        {"sample_id": "c", "token_ids": [6, 7, 8]},
    ]) + "\n")
    provenance = root / "provenance.json"
    provenance.write_text(json.dumps({"external_token_ids": True, "vocabulary_provenance": "synthetic fixture"}))
    return config_path, checkpoint, input_path, provenance


def _collect(root: Path, **budget) -> Path:
    config, checkpoint, input_path, provenance = _fixture(root)
    output = root / "run"
    collect_stage3_run(config_path=config, checkpoint_path=checkpoint, input_path=input_path,
                       output_directory=output, input_provenance=provenance, batch_size=2,
                       repository_root=root, **budget)
    return output


def test_cli_collect_budgets_inspect_export_verify(tmp_path, capsys) -> None:
    config, checkpoint, input_path, provenance = _fixture(tmp_path)
    run = tmp_path / "run"
    assert main(["collect", "--adapter", "stage3-sequence", "--config", str(config), "--checkpoint",
                 str(checkpoint), "--input", str(input_path), "--input-provenance", str(provenance),
                 "--output", str(run), "--batch-size", "2", "--max-samples", "2", "--max-tokens", "4"]) == 0
    store = RunStore.open(run)
    try:
        manifest = store.read_manifest()
        assert manifest["budgets"] == {"max_samples": 2, "max_tokens": 4,
                                       "selected_samples": 2, "selected_tokens": 4}
        assert sum(store.layer_opportunities().values()) == 4
    finally:
        store.close()
    assert main(["inspect", "--run", str(run), "--bank", "layer:0/routed:0", "--limit", "1"]) == 0
    output = capsys.readouterr().out
    assert "conditional" in output and "global" in output and "..." in output
    export_path = tmp_path / "neurons.csv"
    assert main(["export", "--run", str(run), "--format", "csv", "--output", str(export_path)]) == 0
    with export_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and rows[0]["bank_identifier"] and rows[0]["result_label"] == "[host]"
    assert main(["verify", "--run", str(run)]) == 0
    assert not verify_run(run)["violations"]


def test_budget_and_argument_errors_return_two(tmp_path, capsys) -> None:
    assert main(["collect", "--adapter", "stage3-sequence", "--config", "x", "--checkpoint", "x",
                 "--input", "x", "--input-provenance", "x", "--output", "x", "--max-tokens", "0"]) == 2
    assert "max_tokens must be positive" in capsys.readouterr().err
    assert main(["inspect", "--run", "missing", "--bank", "x", "--limit", "-1"]) == 2


def test_verify_violation_returns_one(tmp_path) -> None:
    run = _collect(tmp_path)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "failed"
    manifest_path.write_text(json.dumps(manifest))
    assert main(["verify", "--run", str(run)]) == 1


def test_missing_run_export_returns_two(tmp_path, capsys) -> None:
    assert main(["export", "--run", str(tmp_path / "missing"), "--format", "csv",
                 "--output", str(tmp_path / "out.csv")]) == 2
    assert "error:" in capsys.readouterr().err


def test_serve_uses_read_only_server_and_closes_it(tmp_path, monkeypatch, capsys) -> None:
    from tools.ffn_observatory import server

    calls = {}

    class FakeServer:
        def serve_forever(self):
            calls["served"] = True

        def server_close(self):
            calls["closed"] = True

    def create_server(path, host="127.0.0.1", port=8000):
        calls.update(path=path, host=host, port=port)
        return FakeServer()

    monkeypatch.setattr(server, "create_server", create_server)
    assert main(["serve", "--run", str(tmp_path), "--port", "8123"]) == 0
    assert calls == {"path": Path(tmp_path), "host": "127.0.0.1", "port": 8123,
                     "served": True, "closed": True}
    assert "serving read-only" in capsys.readouterr().out


def test_collect_rejects_bad_provenance_hash(tmp_path) -> None:
    config, checkpoint, input_path, provenance = _fixture(tmp_path)
    provenance.write_text(json.dumps({"tokenizer_sha256": "z" * 64}))
    with pytest.raises(ValueError, match="hex digest"):
        collect_stage3_run(config_path=config, checkpoint_path=checkpoint, input_path=input_path,
                           output_directory=tmp_path / "run", input_provenance=provenance)

