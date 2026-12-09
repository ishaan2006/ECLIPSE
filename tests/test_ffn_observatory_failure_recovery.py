"""Failure, rollback, retry, interrupted-run reconciliation, and persistence integrity through the real runner."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys

import pytest

from tests.test_ffn_observatory_stage3 import REPOSITORY_ROOT, _provenance, _write_fixture_inputs, tiny_config
from tools.ffn_observatory import runner as runner_module
from tools.ffn_observatory.export import export_csv
from tools.ffn_observatory.runner import collect_stage3_run
from tools.ffn_observatory.storage import RunStore, reconcile_interrupted_run
from tools.ffn_observatory.verify import verify_run


def _fail_on_call(monkeypatch, *, call_number: int, error: BaseException, sink: list) -> None:
    """Make the model's forward raise on its Nth call, after recording the model for post-failure checks."""
    original_loader = runner_module.load_stage3_model

    def loader(config_path, checkpoint_path, device):
        model, provenance = original_loader(config_path, checkpoint_path, device)
        sink.append(model)
        original_forward = model.forward
        counter = {"calls": 0}

        def forward(token_ids):
            counter["calls"] += 1
            if counter["calls"] == call_number:
                raise error
            return original_forward(token_ids)

        model.forward = forward
        return model, provenance

    monkeypatch.setattr(runner_module, "load_stage3_model", loader)


def _inputs(tmp_path):
    return _write_fixture_inputs(tmp_path, tiny_config())


def test_forward_failure_on_second_batch_persists_first_batch_and_marks_run_failed(tmp_path, monkeypatch) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    models: list = []
    _fail_on_call(monkeypatch, call_number=2, error=RuntimeError("injected forward failure"), sink=models)
    run = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="injected forward failure"):
        collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                           output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))

    # Observers are detached and the failed batch left no trace.
    assert all(mlp.observer is None for mlp in models[0].mlps)
    store = RunStore.open(run)
    try:
        manifest = store.read_manifest()
        assert store.run_status() == "failed"
        assert manifest["status"] == "failed"
        assert manifest["failed_batches"] == 1
        assert store.committed_batch_count() == 1
        assert manifest["committed_batches"] == 1
    finally:
        store.close()
    report = verify_run(run)
    assert report["status"] == "failed"
    assert report["violations"] == []


def test_keyboard_interrupt_during_forward_is_aborted_and_internally_consistent(tmp_path, monkeypatch) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    _fail_on_call(monkeypatch, call_number=2, error=KeyboardInterrupt(), sink=[])
    run = tmp_path / "aborted-run"
    with pytest.raises(KeyboardInterrupt):
        collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                           output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    report = verify_run(run)
    assert report["status"] == "aborted"
    assert report["violations"] == []


def test_restart_is_a_new_run_linked_to_its_failed_parent(tmp_path, monkeypatch) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    _fail_on_call(monkeypatch, call_number=2, error=RuntimeError("boom"), sink=[])
    failed = tmp_path / "first"
    with pytest.raises(RuntimeError):
        collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                           output_directory=failed, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    monkeypatch.undo()
    restarted = tmp_path / "second"
    summary = collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                                 output_directory=restarted, batch_size=2, parent_run=failed,
                                 repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    assert summary.status == "completed"
    manifest = json.loads((restarted / "manifest.json").read_text())
    assert manifest["parent_run"]["status"] == "failed"
    assert manifest["parent_run"]["path"] == str(failed)
    assert verify_run(restarted)["violations"] == []
    # The failed parent is untouched by the restart.
    assert json.loads((failed / "manifest.json").read_text())["status"] == "failed"


def test_completed_run_cannot_be_used_as_a_restart_parent(tmp_path) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    done = tmp_path / "done"
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=done, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    with pytest.raises(ValueError, match="only aborted, failed or interrupted"):
        collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                           output_directory=tmp_path / "child", parent_run=done, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    assert not (tmp_path / "child").exists()


def test_dead_writer_reconciles_to_interrupted_and_live_writer_does_not(tmp_path) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    run = tmp_path / "crashed"
    # A process that exits immediately gives a pid that is no longer alive.
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    # Simulate a crash: the run never finished and its writer is gone.
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["status"] = "running"
    (run / "manifest.json").write_text(json.dumps(manifest))
    connection = sqlite3.connect(run / "stats.sqlite")
    connection.execute("UPDATE runs SET status = 'running'")
    connection.commit()
    connection.close()
    (run / "writer.lock").write_text(json.dumps({"pid": dead.pid}))

    assert reconcile_interrupted_run(run) == "interrupted"
    assert json.loads((run / "manifest.json").read_text())["status"] == "interrupted"
    assert not (run / "writer.lock").exists()
    assert verify_run(run)["violations"] == []

    live = tmp_path / "live"
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=live, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    manifest = json.loads((live / "manifest.json").read_text())
    manifest["status"] = "running"
    (live / "manifest.json").write_text(json.dumps(manifest))
    connection = sqlite3.connect(live / "stats.sqlite")
    connection.execute("UPDATE runs SET status = 'running'")
    connection.commit()
    connection.close()
    (live / "writer.lock").write_text(json.dumps({"pid": __import__("os").getpid()}))
    assert reconcile_interrupted_run(live) == "running"


def test_verifier_detects_corrupted_routed_partition(tmp_path) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    run = tmp_path / "corrupt"
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    assert verify_run(run)["violations"] == []
    connection = sqlite3.connect(run / "stats.sqlite")
    connection.execute("UPDATE banks SET bank_opportunities = bank_opportunities + 1 WHERE bank_identifier LIKE 'layer:0/routed:0'")
    connection.commit()
    connection.close()
    violations = verify_run(run)["violations"]
    assert any("routed opportunities sum" in v for v in violations)


def test_verifier_detects_activation_exceeding_finite_observations(tmp_path) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    run = tmp_path / "corrupt2"
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    connection = sqlite3.connect(run / "stats.sqlite")
    connection.execute("UPDATE neuron_stats SET activation_count = finite_count + 5 "
                       "WHERE bank_identifier = 'layer:0/routed:0' AND neuron_index = 0")
    connection.commit()
    connection.close()
    assert any("activations exceed finite" in v for v in verify_run(run)["violations"])


def test_failed_csv_export_leaves_neither_output_nor_temp_file(tmp_path, monkeypatch) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    run = tmp_path / "export-run"
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    calls = {"n": 0}
    import tools.ffn_observatory.export as export_module

    real = export_module.bank_neuron_records

    def failing(store, bank, manifest):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full (injected)")
        return real(store, bank, manifest)

    monkeypatch.setattr(export_module, "bank_neuron_records", failing)
    output = tmp_path / "neurons.csv"
    with pytest.raises(OSError, match="disk full"):
        export_csv(run, output)
    assert not output.exists()
    assert not output.with_suffix(".csv.tmp").exists()


def test_manifest_records_real_dtype_and_input_hash_of_parsed_bytes(tmp_path) -> None:
    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    run = tmp_path / "hashes"
    collect_stage3_run(config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
                       output_directory=run, batch_size=2, repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path))
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["dtype"] == "float32"
    assert manifest["input"]["sha256"] == hashlib.sha256(input_path.read_bytes()).hexdigest()
    assert manifest["provenance"]["checkpoint_sha256"] == hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()


def test_input_provenance_must_declare_its_token_source(tmp_path) -> None:
    from tools.ffn_observatory.runner import load_input_provenance

    tokenizer_hash = "a" * 64
    good = tmp_path / "tok.json"
    good.write_text(json.dumps({"tokenizer_sha256": tokenizer_hash}))
    recorded = load_input_provenance(good)
    assert recorded["kind"] == "tokenizer" and recorded["tokenizer_sha256"] == tokenizer_hash

    undeclared = tmp_path / "none.json"
    undeclared.write_text(json.dumps({"note": "trust me"}))
    with pytest.raises(ValueError, match="must declare"):
        load_input_provenance(undeclared)

    no_vocabulary = tmp_path / "ext.json"
    no_vocabulary.write_text(json.dumps({"external_token_ids": True, "vocabulary_provenance": "  "}))
    with pytest.raises(ValueError, match="nonempty vocabulary_provenance"):
        load_input_provenance(no_vocabulary)

    short_hash = tmp_path / "short.json"
    short_hash.write_text(json.dumps({"tokenizer_sha256": "abc"}))
    with pytest.raises(ValueError, match="64-character"):
        load_input_provenance(short_hash)


def test_cli_refuses_collection_without_input_provenance(tmp_path) -> None:
    import os

    config_path, checkpoint_path, input_path = _inputs(tmp_path)
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    result = subprocess.run(
        [sys.executable, "-m", "tools.ffn_observatory", "collect", "--adapter", "stage3-sequence",
         "--config", str(config_path), "--checkpoint", str(checkpoint_path), "--input", str(input_path),
         "--output", str(tmp_path / "no-provenance")],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "--input-provenance" in result.stderr
    assert not (tmp_path / "no-provenance").exists()
