"""Stage 3 adapter: observation parity, routing denominators, and the end-to-end CLI path (F04, F07, F12)."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.ffn_observatory.adapters import stage3_sequence
from tools.ffn_observatory.context import BatchContext
from tools.ffn_observatory.export import export_csv
from tools.ffn_observatory.runner import collect_stage3_run
from tools.ffn_observatory.session import ObservationSession
from tools.ffn_observatory.storage import RunStore
from train.stage3_model import ExpertMLP, Stage3Config, Stage3LanguageModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _provenance(directory: Path) -> Path:
    """Explicit external-vocabulary provenance for synthetic test inputs (token IDs are declared, not tokenized)."""
    path = directory / "input_provenance.json"
    if not path.exists():
        path.write_text(json.dumps({"external_token_ids": True,
                                    "vocabulary_provenance": "synthetic test vocabulary"}), encoding="utf-8")
    return path


def tiny_config(*, qat: bool = True) -> Stage3Config:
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
        qat=qat,
        max_seq_len=16,
    )


def build_model(config: Stage3Config, seed: int = 0) -> Stage3LanguageModel:
    torch.manual_seed(seed)
    model = Stage3LanguageModel(config)
    model.eval()
    return model


class RawRecordingObserver:
    """Test-only observer that keeps raw tensors so counts can be recomputed independently with NumPy."""

    def __init__(self) -> None:
        self.routing: dict[int, np.ndarray] = {}
        self.banks: list[tuple[str, int, np.ndarray]] = []

    def record_routing(self, layer_index, expert_indices) -> None:
        self.routing[layer_index] = expert_indices.cpu().numpy()

    def record_routed_bank(self, layer_index, expert_index, final_values, **_kwargs) -> None:
        self.banks.append((f"layer:{layer_index}/routed:{expert_index}", layer_index, final_values.cpu().numpy()))

    def record_anchor_bank(self, layer_index, final_values, **_kwargs) -> None:
        self.banks.append((f"layer:{layer_index}/anchor", layer_index, final_values.cpu().numpy()))


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_observation_does_not_change_outputs_state_or_rng(device: str) -> None:
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available in this environment")
    config = tiny_config()
    model = build_model(config).to(device)
    tokens = torch.randint(0, config.vocab_size, (3, 7), generator=torch.Generator().manual_seed(1)).to(device)

    rng_before = torch.get_rng_state()
    with torch.no_grad():
        plain = model(tokens)
    rng_after_plain = torch.get_rng_state()

    topology = stage3_sequence.build_topology(config.to_dict(), model_fingerprint="parity")
    records = []
    session = ObservationSession(topology, commit_sink=records.append)
    valid = np.ones((3, 7), dtype=bool)
    session.begin_batch(BatchContext(0, ("a", "b", "c"), valid, np.ones_like(valid)))
    stage3_sequence.attach_session(model, session)
    try:
        with torch.no_grad():
            observed = model(tokens)
        session.end_batch()
    finally:
        stage3_sequence.detach_session(model)
    rng_after_observed = torch.get_rng_state()

    assert type(observed) is type(plain)
    assert observed.dtype == plain.dtype and observed.shape == plain.shape
    assert torch.equal(observed, plain)
    assert torch.equal(rng_before, rng_after_plain)
    assert torch.equal(rng_after_plain, rng_after_observed)
    assert records, "the observed forward must have produced a committed record"
    assert all(mlp.observer is None for mlp in model.mlps)


def test_disabled_observer_leaves_module_without_telemetry_attributes_set() -> None:
    model = build_model(tiny_config())
    for mlp in model.mlps:
        assert mlp.observer is None
        assert mlp.observer_layer_index is None
    assert all(not name.startswith("observer") for name, _ in model.named_buffers())


def test_down_projection_hooks_receive_exact_observer_inputs() -> None:
    """Captured final values equal each actual down layer input, including anchors."""
    model = build_model(tiny_config())
    tokens = torch.tensor([[1, 2, 3, 4]])
    observed: dict[tuple[int, str], torch.Tensor] = {}
    hooks = []
    for layer, mlp in enumerate(model.mlps):
        for expert, down in enumerate(mlp.down):
            hooks.append(down.register_forward_pre_hook(
                lambda _module, args, key=(layer, f"layer:{layer}/routed:{expert}"): observed.__setitem__(key, args[0].detach().clone())
            ))
        hooks.append(mlp.anchor_down.register_forward_pre_hook(
            lambda _module, args, key=(layer, f"layer:{layer}/anchor"): observed.__setitem__(key, args[0].detach().clone())
        ))
    raw = RawRecordingObserver()
    for layer, mlp in enumerate(model.mlps):
        mlp.attach_observer(raw, layer)
    try:
        with torch.no_grad():
            model(tokens)
    finally:
        for mlp in model.mlps:
            mlp.detach_observer()
        for hook in hooks:
            hook.remove()
    for bank_id, _layer, values in raw.banks:
        layer = int(bank_id.split(":")[1].split("/")[0])
        assert torch.equal(torch.from_numpy(values), observed[(layer, bank_id)])


def test_legacy_expert_mlp_capture_is_neutral_and_preserves_output() -> None:
    torch.manual_seed(11)
    mlp = ExpertMLP(4, 5, 3, expert_count=3, qat=False).eval()
    values = torch.randn(2, 4, 4)
    with torch.no_grad():
        expected = mlp(values)
    class LegacyRecorder:
        def __init__(self):
            self.routing = None
            self.banks = {}
        def record_routing(self, layer, indices):
            self.routing = indices.detach().clone()
        def record_routed_bank(self, layer, expert, final_values, **kwargs):
            self.banks[expert] = (final_values.detach().clone(), kwargs.get("selection_mask"))
    recorder = LegacyRecorder()
    mlp.attach_observer(recorder, 0)
    try:
        with torch.no_grad():
            actual = mlp(values)
    finally:
        mlp.detach_observer()
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    assert set(recorder.banks) == {0, 1, 2}
    for expert, (captured, _selection) in recorder.banks.items():
        routed = recorder.routing == expert
        assert torch.count_nonzero(captured[~routed]) == 0
        assert torch.count_nonzero(captured[routed]) > 0


def test_double_attach_is_refused() -> None:
    model = build_model(tiny_config())
    model.mlps[0].attach_observer(object(), 0)
    with pytest.raises(RuntimeError):
        model.mlps[0].attach_observer(object(), 0)
    model.mlps[0].detach_observer()


def test_routing_denominators_and_counts_match_independent_numpy_recount() -> None:
    config = tiny_config()
    model = build_model(config, seed=3)
    tokens = torch.randint(0, config.vocab_size, (2, 6), generator=torch.Generator().manual_seed(4))
    valid = np.ones((2, 6), dtype=bool)
    valid[1, 4:] = False  # two padding positions at the end of sample 1
    topology = stage3_sequence.build_topology(config.to_dict(), model_fingerprint="recount")

    records = []
    session = ObservationSession(topology, commit_sink=records.append)
    raw = RawRecordingObserver()
    session.begin_batch(BatchContext(0, ("a", "b"), valid, np.ones_like(valid)))
    for layer_index, mlp in enumerate(model.mlps):
        mlp.attach_observer(_FanOut(session, raw), layer_index)
    try:
        with torch.no_grad():
            model(tokens)
        session.end_batch()
    finally:
        for mlp in model.mlps:
            mlp.detach_observer()
    record = records[0]

    valid_rows = int(valid.sum())
    assert valid_rows == 10
    for layer_index in range(config.num_layers):
        routing = raw.routing[layer_index]
        assert record.layer_opportunities[layer_index] == valid_rows
        routed_total = 0
        for expert_index in range(config.expert_count):
            bank_id = f"layer:{layer_index}/routed:{expert_index}"
            expected_eligible = valid & (routing == expert_index)
            routed_total += int(expected_eligible.sum())
            if bank_id in record.bank_accumulators:
                accumulator = record.bank_accumulators[bank_id]
                assert accumulator.bank_opportunities == int(expected_eligible.sum())
                raw_values = next(values for name, _layer, values in raw.banks if name == bank_id)
                expected_activation = (
                    (raw_values != 0) & np.isfinite(raw_values) & expected_eligible[..., None]
                ).sum(axis=(0, 1))
                assert accumulator.activation_count.tolist() == expected_activation.tolist()
            else:
                assert expected_eligible.sum() == 0, f"{bank_id} has eligible rows but was not recorded"
        assert routed_total == valid_rows, "routed opportunities must partition the layer's valid rows"

        anchor = record.bank_accumulators[f"layer:{layer_index}/anchor"]
        assert anchor.bank_opportunities == valid_rows


class _FanOut:
    """Forward each observer callback to both the session and a raw recorder (test helper only)."""

    def __init__(self, *targets) -> None:
        self._targets = targets

    def record_routing(self, layer_index, expert_indices) -> None:
        for target in self._targets:
            target.record_routing(layer_index, expert_indices)

    def record_routed_bank(self, layer_index, expert_index, final_values, **kwargs) -> None:
        for target in self._targets:
            target.record_routed_bank(layer_index, expert_index, final_values, **kwargs)

    def record_anchor_bank(self, layer_index, final_values, **kwargs) -> None:
        for target in self._targets:
            target.record_anchor_bank(layer_index, final_values, **kwargs)


def test_unquantized_model_reports_quantization_counters_as_unavailable() -> None:
    config = tiny_config(qat=False)
    model = build_model(config)
    topology = stage3_sequence.build_topology(config.to_dict(), model_fingerprint="noqat")
    records = []
    session = ObservationSession(topology, commit_sink=records.append)
    valid = np.ones((1, 4), dtype=bool)
    session.begin_batch(BatchContext(0, ("only",), valid, np.ones_like(valid)))
    stage3_sequence.attach_session(model, session)
    try:
        model(torch.zeros((1, 4), dtype=torch.long))
        session.end_batch()
    finally:
        stage3_sequence.detach_session(model)
    for accumulator in records[0].bank_accumulators.values():
        assert "boundary_count" not in accumulator.optional_counts
        assert "saturation_count" not in accumulator.optional_counts
        assert accumulator.quantization is None


def test_build_topology_rejects_missing_keys_and_bad_anchor_width() -> None:
    with pytest.raises(ValueError, match="missing required keys"):
        stage3_sequence.build_topology({"num_layers": 1}, model_fingerprint="x")
    bad = dataclasses.asdict(tiny_config())
    bad["shared_anchor_units"] = 16
    with pytest.raises(ValueError, match="shared_anchor_units"):
        stage3_sequence.build_topology(bad, model_fingerprint="x")


def _write_fixture_inputs(directory: Path, config: Stage3Config) -> tuple[Path, Path, Path]:
    config_path = directory / "config.json"
    config_dict = config.to_dict()
    config_path.write_text(json.dumps(config_dict), encoding="utf-8")
    model = build_model(config, seed=5)
    checkpoint_path = directory / "state.pt"
    torch.save(model.state_dict(), checkpoint_path)
    records = [
        {"sample_id": "alpha", "token_ids": [1, 2, 3, 4, 5]},
        {"sample_id": "beta", "token_ids": [9, 8, 7], "group": "short"},
        {"sample_id": "gamma", "token_ids": [0, 31, 15, 15, 2, 6, 6]},
    ]
    input_path = directory / "records.jsonl"
    input_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return config_path, checkpoint_path, input_path


def test_collect_inspect_export_reopen_end_to_end(tmp_path) -> None:
    config = tiny_config()
    config_path, checkpoint_path, input_path = _write_fixture_inputs(tmp_path, config)
    run_directory = tmp_path / "run"
    summary = collect_stage3_run(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        input_path=input_path,
        output_directory=run_directory,
        batch_size=2,
        repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path),
    )
    assert summary.status == "completed"
    assert summary.committed_batches == 2  # 3 samples in batches of 2
    assert summary.observation_rows == 5 + 3 + 7

    store = RunStore.open(run_directory)
    try:
        manifest = store.read_manifest()
        assert manifest["status"] == "completed"
        assert manifest["result_label"] == "[host]"
        assert manifest["scope"] == "corpus_positions"
        assert manifest["trace_policy"] == "off"
        assert manifest["provenance"]["checkpoint_sha256"]
        assert store.committed_batch_count() == 2
    finally:
        store.close()

    csv_path = tmp_path / "neurons.csv"
    rows = export_csv(run_directory, csv_path)
    expected_neurons = config.num_layers * (config.expert_count * (config.expert_hidden - 4) + 4)
    assert rows == expected_neurons
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == expected_neurons + 1
    header = lines[0].split(",")
    assert "result_label" in header and "conditional_rate" in header

    with pytest.raises(FileExistsError):
        collect_stage3_run(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_path=input_path,
            output_directory=run_directory,
            repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path),
        )


def test_cli_collect_then_inspect_without_model(tmp_path) -> None:
    config = tiny_config()
    config_path, checkpoint_path, input_path = _write_fixture_inputs(tmp_path, config)
    run_directory = tmp_path / "cli-run"
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    python = sys.executable

    collect = subprocess.run(
        [
            python, "-m", "tools.ffn_observatory", "collect",
            "--adapter", "stage3-sequence",
            "--config", str(config_path),
            "--checkpoint", str(checkpoint_path),
            "--input", str(input_path),
            "--input-provenance", str(_provenance(tmp_path)),
            "--output", str(run_directory),
            "--batch-size", "2",
        ],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert collect.returncode == 0, collect.stderr
    assert "[host]" in collect.stdout

    inspect = subprocess.run(
        [python, "-m", "tools.ffn_observatory", "inspect", "--run", str(run_directory), "--bank", "layer:0/routed:0"],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert inspect.returncode == 0, inspect.stderr
    assert "bank=layer:0/routed:0" in inspect.stdout

    duplicate_input = tmp_path / "dup.jsonl"
    duplicate_input.write_text('{"sample_id":"a","token_ids":[1]}\n{"sample_id":"a","token_ids":[2]}\n')
    rejected = subprocess.run(
        [
            python, "-m", "tools.ffn_observatory", "collect",
            "--adapter", "stage3-sequence",
            "--config", str(config_path),
            "--checkpoint", str(checkpoint_path),
            "--input", str(duplicate_input),
            "--input-provenance", str(_provenance(tmp_path)),
            "--output", str(tmp_path / "dup-run"),
        ],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert rejected.returncode == 2
    assert "duplicate sample_id" in rejected.stderr
    assert not (tmp_path / "dup-run").exists()


def test_input_over_model_length_is_rejected_not_truncated(tmp_path) -> None:
    config = tiny_config()
    config_path, checkpoint_path, _ = _write_fixture_inputs(tmp_path, config)
    too_long = tmp_path / "long.jsonl"
    too_long.write_text(json.dumps({"sample_id": "x", "token_ids": list(range(17))}) + "\n")
    with pytest.raises(ValueError, match="does not truncate"):
        collect_stage3_run(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_path=too_long,
            output_directory=tmp_path / "long-run",
            repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path),
        )
    assert not (tmp_path / "long-run").exists()


def test_config_with_unknown_key_is_refused(tmp_path) -> None:
    config = tiny_config()
    config_path, checkpoint_path, input_path = _write_fixture_inputs(tmp_path, config)
    payload = json.loads(config_path.read_text())
    payload["not_a_real_option"] = 1
    config_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unknown config keys"):
        collect_stage3_run(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_path=input_path,
            output_directory=tmp_path / "unknown-run",
            repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path),
        )


def test_forward_exception_detaches_observer_and_discards_batch(tmp_path, monkeypatch) -> None:
    """Failed observation must leave the model clean and commit nothing (state register: intervention cleanup)."""
    config = tiny_config()
    model = build_model(config)
    topology = stage3_sequence.build_topology(config.to_dict(), model_fingerprint="cleanup")
    records = []
    session = ObservationSession(topology, commit_sink=records.append)
    valid = np.ones((1, 4), dtype=bool)
    session.begin_batch(BatchContext(0, ("only",), valid, np.ones_like(valid)))
    stage3_sequence.attach_session(model, session)
    with pytest.raises(RuntimeError, match="injected"):
        try:
            _ = model(torch.zeros((1, 4), dtype=torch.long))
            raise RuntimeError("injected failure after the forward pass")
        finally:
            stage3_sequence.detach_session(model)
            session.abort_batch()
    assert all(mlp.observer is None for mlp in model.mlps)
    assert session.state == "idle"
    assert records == []


def test_interrupted_collection_is_recorded_as_aborted_and_keeps_committed_batches(tmp_path, monkeypatch) -> None:
    from tools.ffn_observatory import runner as runner_module

    config = tiny_config()
    config_path, checkpoint_path, input_path = _write_fixture_inputs(tmp_path, config)
    original_batches = runner_module.build_batches

    def interrupted_batches(records, *, batch_size, pad_token_id):
        iterator = original_batches(records, batch_size=batch_size, pad_token_id=pad_token_id)
        yield next(iterator)  # first batch completes and commits
        raise KeyboardInterrupt

    monkeypatch.setattr(runner_module, "build_batches", interrupted_batches)
    run_directory = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        collect_stage3_run(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_path=input_path,
            output_directory=run_directory,
            batch_size=2,
            repository_root=REPOSITORY_ROOT, input_provenance=_provenance(tmp_path),
        )
    store = RunStore.open(run_directory)
    try:
        assert store.run_status() == "aborted"
        assert store.committed_batch_count() == 1
        assert store.read_manifest()["status"] == "aborted"
    finally:
        store.close()


def test_empty_input_is_a_validation_failure(tmp_path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n")
    from tools.ffn_observatory.runner import read_input_records

    with pytest.raises(ValueError, match="contains no records"):
        read_input_records(empty, vocabulary_size=32, max_sequence_length=16)


def test_training_wrapper_checkpoint_loads_and_mismatched_embedded_config_is_refused(tmp_path) -> None:
    """Regression: the trained S3-T19b file is a training wrapper, not a bare state dict."""
    from tools.ffn_observatory.runner import load_stage3_model

    config = tiny_config()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    model = build_model(config, seed=9)
    wrapped = tmp_path / "wrapped.pt"
    embedded = config.to_dict()
    torch.save(
        {"arm_name": "unit", "iteration": 7, "config": embedded, "model_state_dict": model.state_dict()},
        wrapped,
    )
    loaded, provenance = load_stage3_model(config_path, wrapped, "cpu")
    assert provenance["checkpoint_format"] == "training-wrapper:model_state_dict"
    assert provenance["checkpoint_metadata"] == {"arm_name": "unit", "iteration": 7}
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)

    wrong = dict(embedded, width=32)
    torch.save({"config": wrong, "model_state_dict": model.state_dict()}, tmp_path / "wrong.pt")
    with pytest.raises(ValueError, match="different architecture"):
        load_stage3_model(config_path, tmp_path / "wrong.pt", "cpu")


def test_runner_rejects_model_training_mode_with_clear_error(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(tiny_config().to_dict()), encoding="utf-8")
    checkpoint_path = tmp_path / "model.pt"
    torch.save(build_model(tiny_config(), seed=3).state_dict(), checkpoint_path)
    inputs = tmp_path / "input.jsonl"
    inputs.write_text('{"sample_id":"s0","token_ids":[1,2]}\n', encoding="utf-8")
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        '{"external_token_ids":true,"vocabulary_provenance":"unit fixture vocabulary"}', encoding="utf-8"
    )
    original = __import__("tools.ffn_observatory.runner", fromlist=["load_stage3_model"]).load_stage3_model

    def training_model(*args, **kwargs):
        model, details = original(*args, **kwargs)
        model.train()
        return model, details

    monkeypatch.setattr("tools.ffn_observatory.runner.load_stage3_model", training_model)
    with pytest.raises(RuntimeError, match="requires evaluation mode.*model.eval"):
        collect_stage3_run(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            input_path=inputs,
            output_directory=tmp_path / "run",
            input_provenance=provenance,
        )
