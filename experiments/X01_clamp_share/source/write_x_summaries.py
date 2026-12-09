"""Write the small result files of X01-X05 and X14 from the collect runs under build/x01/ [host].

Run from the repository root: PYTHONPATH=$PWD python experiments/X01_clamp_share/source/write_x_summaries.py
Inputs: build/x01/run_mps_a, run_mps_b, run_cpu_a (collect runs on the gold_reply variant). Nothing is estimated.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from tools.ffn_observatory.research.run_stats_report import (
    boundary_counts,
    clamp_share,
    diff_runs,
    firing_rate_spectrum,
    load_run_banks,
    never_selected_neurons,
    tokens_per_expert,
)

ROOT = Path(".")
RUNS = ROOT / "build/x01"
EXPERIMENTS = ROOT / "experiments"
LABEL = "[host]"


def write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def neuron_rows(run: Path, where: str) -> list[tuple]:
    connection = sqlite3.connect(f"file:{run / 'stats.sqlite'}?mode=ro", uri=True)
    try:
        return connection.execute(
            "SELECT n.bank_identifier, n.neuron_index, n.activation_count, n.pre_mask_nonzero_count, n.selected_count,"
            " b.bank_opportunities FROM neuron_stats n JOIN banks b USING (bank_identifier) WHERE " + where
        ).fetchall()
    finally:
        connection.close()


def main() -> None:
    banks = load_run_banks(RUNS / "run_mps_a")
    clamp = clamp_share(banks)
    write_csv(EXPERIMENTS / "X01_clamp_share/results.csv", ["layer", "firings", "at_clamp_maximum_code_255", "share", "label"],
              [[layer, d["firings"], d["at_clamp_maximum"], d["share"], LABEL] for layer, d in clamp["by_layer"].items()]
              + [["all", clamp["firings"], clamp["at_clamp_maximum"], clamp["share"], LABEL]])
    write_json(EXPERIMENTS / "X01_clamp_share/summary.json", {"label": LABEL, "clamp_share": clamp,
               "falsifying_number": "share >= 0.10", "falsified": clamp["share"] >= 0.10})

    spectrum = firing_rate_spectrum(banks)
    dead = neuron_rows(RUNS / "run_mps_a", "n.activation_count = 0")
    write_json(EXPERIMENTS / "X02_neuron_firing_rates/summary.json", {
        "label": LABEL, "spectrum": spectrum,
        "dead_neurons": [{"bank": r[0], "neuron": r[1], "pre_mask_nonzero_rows": r[3], "bank_opportunities": r[5]}
                         for r in dead],
        "falsifying_numbers": "dead >= 614 or always_on >= 62",
        "falsified": spectrum["dead"] >= 614 or spectrum["always_on"] >= 62})

    routing = tokens_per_expert(banks)
    write_csv(EXPERIMENTS / "X03_expert_routing/results.csv", ["layer", "expert", "routed_rows", "share_of_layer", "label"],
              [[layer["layer_index"], expert, count, count / layer["total"], LABEL]
               for layer in routing["layers"] for expert, count in layer["opportunities"].items()])
    write_json(EXPERIMENTS / "X03_expert_routing/summary.json", {
        "label": LABEL, "tokens_per_expert": routing,
        "falsifying_number": "any layer largest share >= 0.70", "falsified": bool(routing["collapsed_layers"])})

    losers = never_selected_neurons(banks)
    loser_rows = neuron_rows(RUNS / "run_mps_a", "n.pre_mask_nonzero_count > 0 AND n.selected_count = 0")
    write_json(EXPERIMENTS / "X04_topk_losers/summary.json", {
        "label": LABEL, "never_selected": losers,
        "loser_neurons_detail": [{"bank": r[0], "neuron": r[1], "pre_mask_nonzero_rows": r[3], "bank_opportunities": r[5]}
                                 for r in loser_rows],
        "falsifying_numbers": "loser_neurons >= 614 or cut_share <= 0.50",
        "falsified": losers["loser_neurons"] >= 614 or losers["cut_share"] <= 0.5})

    boundaries = boundary_counts(banks)
    write_json(EXPERIMENTS / "X05_precision_loss/summary.json", {
        "label": LABEL, "boundary_counts": boundaries,
        "falsifying_number": "quantization_zero_total <= saturation_total",
        "falsified": boundaries["quantization_zero_total"] <= boundaries["saturation_total"]})

    same_device = diff_runs(banks, load_run_banks(RUNS / "run_mps_b"))
    cross_device = diff_runs(banks, load_run_banks(RUNS / "run_cpu_a"))
    write_json(EXPERIMENTS / "X14_collect_determinism/summary.json", {
        "label": LABEL, "mps_vs_mps": same_device, "mps_vs_cpu": cross_device,
        "falsified": (not same_device["integer_counters_identical"]) or cross_device["integer_counters_identical"]
        or cross_device["total_activation_count_relative_difference"] >= 0.001})


if __name__ == "__main__":
    main()
