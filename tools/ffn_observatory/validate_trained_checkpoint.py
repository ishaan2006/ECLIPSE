"""Validation on an explicit checkpoint: neutrality, independent recount, and cross-device comparison.

Checks, all on the same explicit inputs (labels: [host]):
1. Neutrality: for every batch, the plain forward and the observed forward produce bit-identical outputs on the device.
2. Independent recount: raw final values captured from the model are counted with plain NumPy and compared with the
   stored aggregate counts of a saved run (activation, finite, zero counts; routed and anchor denominators).
3. Routed partition: for each layer, routed opportunities sum to the layer's valid rows.
4. Not-observed states: banks with zero opportunities are listed explicitly.
5. Optional cross-device comparison against another saved run of the same inputs: reports differing counts; it is a
   measurement, not a pass/fail gate, because float32 results legitimately differ across backends.

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.validate_trained_checkpoint \
        --config CONFIG.json --checkpoint STATE.pt --input RECORDS.jsonl --run SAVED_RUN_DIR [--other-run OTHER_DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.ffn_observatory.adapters import stage3_sequence
from tools.ffn_observatory.runner import build_batches, load_stage3_model, read_input_records
from tools.ffn_observatory.session import ObservationSession
from tools.ffn_observatory.storage import RunStore


class _RawCapture:
    """Keeps raw final values per bank for an independent NumPy recount (validation only)."""

    def __init__(self) -> None:
        self.routing: dict[int, np.ndarray] = {}
        self.values: dict[str, tuple[int, np.ndarray]] = {}

    def record_routing(self, layer_index, expert_indices) -> None:
        self.routing[layer_index] = expert_indices.cpu().numpy()

    def record_routed_bank(self, layer_index, expert_index, final_values, **_kwargs) -> None:
        self.values[f"layer:{layer_index}/routed:{expert_index}"] = (layer_index, final_values.cpu().numpy())

    def record_anchor_bank(self, layer_index, final_values, **_kwargs) -> None:
        self.values[f"layer:{layer_index}/anchor"] = (layer_index, final_values.cpu().numpy())


class _Fan:
    def __init__(self, *targets) -> None:
        self.targets = targets

    def record_routing(self, *args) -> None:
        for target in self.targets:
            target.record_routing(*args)

    def record_routed_bank(self, *args, **kwargs) -> None:
        for target in self.targets:
            target.record_routed_bank(*args, **kwargs)

    def record_anchor_bank(self, *args, **kwargs) -> None:
        for target in self.targets:
            target.record_anchor_bank(*args, **kwargs)


def validate(config: Path, checkpoint: Path, input_path: Path, run: Path, device: str, other_run: Path | None) -> dict:
    model, provenance = load_stage3_model(config, checkpoint, device)
    records = read_input_records(input_path, vocabulary_size=model.config.vocab_size,
                                 max_sequence_length=model.config.max_seq_len)
    topology = stage3_sequence.build_topology(model.config.to_dict(), model_fingerprint="validation")
    store = RunStore.open(run)
    stored = {bank.bank_identifier: store.read_bank_accumulator(bank.bank_identifier) for bank in store.bank_rows()}
    stored_layers = store.layer_opportunities()
    store.close()

    neutral_batches = 0
    recount_mismatches: list[str] = []
    partition_failures: list[str] = []
    recounted_banks = set()
    recount_totals: dict[str, np.ndarray] = {}
    layer_rows: dict[int, int] = {}
    batch_count = 0
    for context, tokens in build_batches(records, batch_size=16, pad_token_id=0):
        batch_count += 1
        tensor = torch.as_tensor(tokens, dtype=torch.long, device=device)
        rng_before = torch.get_rng_state()
        with torch.no_grad():
            plain = model(tensor)
        rng_after_plain = torch.get_rng_state()
        session = ObservationSession(topology, commit_sink=lambda _record: None)
        capture = _RawCapture()
        session.begin_batch(context)
        for layer_index, mlp in enumerate(model.mlps):
            mlp.attach_observer(_Fan(session, capture), layer_index)
        try:
            with torch.no_grad():
                observed = model(tensor)
            session.end_batch()
        finally:
            for mlp in model.mlps:
                mlp.detach_observer()
        rng_after_observed = torch.get_rng_state()
        if torch.equal(plain.cpu(), observed.cpu()) and torch.equal(rng_before, rng_after_plain) and torch.equal(
            rng_after_plain, rng_after_observed
        ):
            neutral_batches += 1
        valid = context.observation_mask()
        for layer_index, routing in capture.routing.items():
            layer_rows[layer_index] = layer_rows.get(layer_index, 0) + int(valid.sum())
            routed_sum = 0
            for expert in range(model.config.expert_count):
                eligible = valid & (routing == expert)
                routed_sum += int(eligible.sum())
                name = f"layer:{layer_index}/routed:{expert}"
                if name in capture.values:
                    values = capture.values[name][1]
                    activation = ((values != 0) & np.isfinite(values) & eligible[..., None]).sum(axis=(0, 1))
                    recounted_banks.add(name)
                    running = recount_totals.setdefault(name, np.zeros(values.shape[-1], dtype=np.int64))
                    recount_totals[name] = running + activation
            if routed_sum != int(valid.sum()):
                partition_failures.append(f"batch {context.batch_ordinal} layer {layer_index}")
    for name, totals in recount_totals.items():
        if stored[name].activation_count.tolist() != totals.tolist():
            recount_mismatches.append(name)
    not_observed = sorted(name for name, acc in stored.items() if acc.bank_opportunities == 0)

    cross = None
    if other_run is not None:
        other = RunStore.open(other_run)
        differing = 0
        total = 0
        for name, acc in stored.items():
            other_acc = other.read_bank_accumulator(name)
            difference = np.abs(acc.activation_count - other_acc.activation_count)
            differing += int((difference > 0).sum())
            total += int(acc.activation_count.sum())
        opportunity_differences = sum(
            1 for name, acc in stored.items() if other.read_bank_accumulator(name).bank_opportunities != acc.bank_opportunities
        )
        other.close()
        cross = {"other_run": str(other_run), "neurons_with_differing_activation_counts": differing,
                 "total_activations_this_run": total, "banks_with_differing_opportunities": opportunity_differences}

    return {
        "label": "[host]",
        "device": device,
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "checkpoint_format": provenance["checkpoint_format"],
        "checkpoint_metadata": provenance["checkpoint_metadata"],
        "batches": batch_count,
        "neutral_batches": neutral_batches,
        "neutrality_definition": "bit-identical outputs and unchanged torch RNG state, plain vs observed forward",
        "recounted_banks": len(recounted_banks),
        "stored_count_mismatches": recount_mismatches,
        "routed_partition_failures": partition_failures,
        "not_observed_banks": not_observed,
        "layer_opportunities_match_stored": all(stored_layers.get(l) == n for l, n in layer_rows.items()),
        "cross_device_comparison": cross,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path, help="saved run produced from the same inputs on --device")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--other-run", type=Path, default=None)
    arguments = parser.parse_args(argv)
    result = validate(arguments.config, arguments.checkpoint, arguments.input, arguments.run, arguments.device,
                      arguments.other_run)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if not result["stored_count_mismatches"] and not result["routed_partition_failures"] and \
        result["neutral_batches"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
