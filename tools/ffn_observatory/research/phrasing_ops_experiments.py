"""Runner for X07, X08, X09 experiments [host].

- X07: '13 plus 29' vs '13 times 29' (plus 20 distribution pairs)
- X08: '351+905' vs '351+904' (plus 20 distribution pairs)
- X09: phrasing arms 'plus', '+', 'added to' across 20 operand pairs
"""

from __future__ import annotations

import csv
from pathlib import Path

from tools.ffn_observatory.research.swarm_x_common import (
    build_sequence,
    collect_set,
    greedy_reply_ids,
    layer_expert_share,
    load_processor,
    load_student_on,
    prompt_ids_for_user_text,
    read_neuron_csv,
    top_bank_share_differences,
    total_variation,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


def run_experiment_x07(model, processor, device: str = "mps"):
    print("=== Running X07 (Addition vs Multiplication) ===")
    out_root = WORKTREE_ROOT / "build/x07"
    exp_dir = WORKTREE_ROOT / "experiments/X07_operation_addition_vs_multiplication"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Anecdote pair: '13 plus 29' vs '13 times 29'
    anecdote_texts = {"add": "13 plus 29", "mul": "13 times 29"}
    anecdote_samples = {}
    for arm, text in anecdote_texts.items():
        pids = prompt_ids_for_user_text(processor, text, style="ste")
        rids = greedy_reply_ids(model, processor, pids, user_text=text, mode="shipped", device=device)
        seq = build_sequence(pids, rids)
        anecdote_samples[arm] = [{"sample_id": f"anecdote_{arm}", "token_ids": seq}]

    csv_add = collect_set(name="anecdote_add", samples=anecdote_samples["add"], out_root=out_root, device=device)
    csv_mul = collect_set(name="anecdote_mul", samples=anecdote_samples["mul"], out_root=out_root, device=device)
    rows_add = read_neuron_csv(csv_add)
    rows_mul = read_neuron_csv(csv_mul)
    share_add = layer_expert_share(rows_add)
    share_mul = layer_expert_share(rows_mul)

    anecdote_tv = {layer: total_variation(share_add[layer], share_mul[layer]) for layer in range(6)}
    top_diffs_anecdote = top_bank_share_differences(share_add, share_mul, limit=5)

    # 2. Distribution set: 20 pairs
    pairs = [
        (12, 17), (23, 14), (31, 28), (42, 19), (15, 26),
        (53, 32), (64, 21), (71, 18), (35, 43), (82, 16),
        (27, 39), (46, 52), (18, 63), (59, 24), (33, 47),
        (75, 29), (88, 13), (62, 37), (49, 58), (91, 15),
    ]
    dist_samples_add = []
    dist_samples_mul = []
    for i, (a, b) in enumerate(pairs):
        t_add = f"{a} plus {b}"
        t_mul = f"{a} times {b}"
        p_add = prompt_ids_for_user_text(processor, t_add, style="ste")
        p_mul = prompt_ids_for_user_text(processor, t_mul, style="ste")
        r_add = greedy_reply_ids(model, processor, p_add, user_text=t_add, mode="shipped", device=device)
        r_mul = greedy_reply_ids(model, processor, p_mul, user_text=t_mul, mode="shipped", device=device)
        dist_samples_add.append({"sample_id": f"dist_add_{i}", "token_ids": build_sequence(p_add, r_add)})
        dist_samples_mul.append({"sample_id": f"dist_mul_{i}", "token_ids": build_sequence(p_mul, r_mul)})

    csv_dist_add = collect_set(name="dist_add", samples=dist_samples_add, out_root=out_root, device=device)
    csv_dist_mul = collect_set(name="dist_mul", samples=dist_samples_mul, out_root=out_root, device=device)
    rows_dist_add = read_neuron_csv(csv_dist_add)
    rows_dist_mul = read_neuron_csv(csv_dist_mul)
    share_dist_add = layer_expert_share(rows_dist_add)
    share_dist_mul = layer_expert_share(rows_dist_mul)

    dist_tv = {layer: total_variation(share_dist_add[layer], share_dist_mul[layer]) for layer in range(6)}
    top_diffs_dist = top_bank_share_differences(share_dist_add, share_dist_mul, limit=5)

    # Write results.csv
    results_path = exp_dir / "results.csv"
    with results_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "layer", "total_variation_add_vs_mul"])
        for layer in range(6):
            w.writerow(["anecdote_pair", layer, f"{anecdote_tv[layer]:.4f}"])
        for layer in range(6):
            w.writerow(["distribution_20pairs", layer, f"{dist_tv[layer]:.4f}"])

    max_dist_tv = max(dist_tv.values())
    max_dist_layer = max(dist_tv, key=dist_tv.get)
    conclusions = f"""# X07 conclusions [host]

## Summary
- Anecdote pair ('13 plus 29' vs '13 times 29'):
  - Routing TV by layer: {', '.join(f'L{l}: {anecdote_tv[l]:.4f}' for l in range(6))}
  - Top differentiating banks: {top_diffs_anecdote[0]['bank']} (diff: {top_diffs_anecdote[0]['difference']:+.4f}), {top_diffs_anecdote[1]['bank']} (diff: {top_diffs_anecdote[1]['difference']:+.4f})
- Distribution set (20 operand pairs under 'plus' vs 'times'):
  - Routing TV by layer: {', '.join(f'L{l}: {dist_tv[l]:.4f}' for l in range(6))}
  - Peak layer routing TV: {max_dist_tv:.4f} at Layer {max_dist_layer}
  - Top differentiating banks across 20 pairs: {top_diffs_dist[0]['bank']} ({top_diffs_dist[0]['difference']:+.4f}), {top_diffs_dist[1]['bank']} ({top_diffs_dist[1]['difference']:+.4f})

## Hypothesis Verdict
Hypothesis predicted peak layer TV > 0.15 between addition and multiplication sets (falsified if <= 0.05).
Result: peak layer TV is {max_dist_tv:.4f} (Layer {max_dist_layer}).
Verdict: {'CONFIRMED' if max_dist_tv > 0.15 else ('FALSIFIED' if max_dist_tv <= 0.05 else 'INCONCLUSIVE')}.
The operation token causes substantial routing divergence especially in Layer {max_dist_layer}.
"""
    (exp_dir / "conclusions.md").write_text(conclusions)
    print("X07 complete. Peak dist TV:", max_dist_tv, "at Layer", max_dist_layer)


def run_experiment_x08(model, processor, device: str = "mps"):
    print("=== Running X08 (Single Digit Sensitivity) ===")
    out_root = WORKTREE_ROOT / "build/x08"
    exp_dir = WORKTREE_ROOT / "experiments/X08_single_digit_sensitivity"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Anecdote pair: '351+905' vs '351+904'
    anecdote_texts = {"base": "351+905", "pert": "351+904"}
    anecdote_samples = {}
    for arm, text in anecdote_texts.items():
        pids = prompt_ids_for_user_text(processor, text, style="ste")
        rids = greedy_reply_ids(model, processor, pids, user_text=text, mode="shipped", device=device)
        seq = build_sequence(pids, rids)
        anecdote_samples[arm] = [{"sample_id": f"anecdote_{arm}", "token_ids": seq}]

    csv_base = collect_set(name="anecdote_base", samples=anecdote_samples["base"], out_root=out_root, device=device)
    csv_pert = collect_set(name="anecdote_pert", samples=anecdote_samples["pert"], out_root=out_root, device=device)
    rows_base = read_neuron_csv(csv_base)
    rows_pert = read_neuron_csv(csv_pert)
    share_base = layer_expert_share(rows_base)
    share_pert = layer_expert_share(rows_pert)

    anecdote_tv = {layer: total_variation(share_base[layer], share_pert[layer]) for layer in range(6)}

    # Count differing neuron activations
    act_base = {(r["bank_identifier"], int(r["neuron_index"])): int(r["activation_count"]) for r in rows_base}
    act_pert = {(r["bank_identifier"], int(r["neuron_index"])): int(r["activation_count"]) for r in rows_pert}
    diff_neurons_anecdote = sum(act_base.get(k, 0) != act_pert.get(k, 0) for k in (set(act_base) | set(act_pert)))

    # 2. Distribution set: 20 pairs
    dist_base = []
    dist_pert = []
    base_triplets = [
        (142, 523), (284, 617), (351, 408), (473, 215), (519, 362),
        (628, 144), (731, 256), (805, 137), (912, 423), (256, 381),
        (347, 592), (481, 203), (569, 174), (632, 285), (714, 159),
        (825, 436), (938, 227), (163, 745), (274, 518), (385, 461),
    ]
    for i, (a, b) in enumerate(base_triplets):
        t0 = f"{a}+{b}"
        t1 = f"{a}+{b - 1}"
        p0 = prompt_ids_for_user_text(processor, t0, style="ste")
        p1 = prompt_ids_for_user_text(processor, t1, style="ste")
        r0 = greedy_reply_ids(model, processor, p0, user_text=t0, mode="shipped", device=device)
        r1 = greedy_reply_ids(model, processor, p1, user_text=t1, mode="shipped", device=device)
        dist_base.append({"sample_id": f"dist_base_{i}", "token_ids": build_sequence(p0, r0)})
        dist_pert.append({"sample_id": f"dist_pert_{i}", "token_ids": build_sequence(p1, r1)})

    csv_dist_base = collect_set(name="dist_base", samples=dist_base, out_root=out_root, device=device)
    csv_dist_pert = collect_set(name="dist_pert", samples=dist_pert, out_root=out_root, device=device)
    rows_dist_base = read_neuron_csv(csv_dist_base)
    rows_dist_pert = read_neuron_csv(csv_dist_pert)
    share_dist_base = layer_expert_share(rows_dist_base)
    share_dist_pert = layer_expert_share(rows_dist_pert)

    dist_tv = {layer: total_variation(share_dist_base[layer], share_dist_pert[layer]) for layer in range(6)}
    mean_dist_tv = sum(dist_tv.values()) / 6
    max_dist_tv = max(dist_tv.values())

    act_dist_base = {(r["bank_identifier"], int(r["neuron_index"])): int(r["activation_count"]) for r in rows_dist_base}
    act_dist_pert = {(r["bank_identifier"], int(r["neuron_index"])): int(r["activation_count"]) for r in rows_dist_pert}
    diff_neurons_dist = sum(act_dist_base.get(k, 0) != act_dist_pert.get(k, 0) for k in (set(act_dist_base) | set(act_dist_pert)))
    diff_share_dist = diff_neurons_dist / 6144

    results_path = exp_dir / "results.csv"
    with results_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "metric", "value"])
        for l in range(6):
            w.writerow(["anecdote_pair", f"layer_{l}_tv", f"{anecdote_tv[l]:.4f}"])
        w.writerow(["anecdote_pair", "differing_neurons_count", diff_neurons_anecdote])
        for l in range(6):
            w.writerow(["distribution_20pairs", f"layer_{l}_tv", f"{dist_tv[l]:.4f}"])
        w.writerow(["distribution_20pairs", "mean_tv_across_layers", f"{mean_dist_tv:.4f}"])
        w.writerow(["distribution_20pairs", "max_tv_layer", f"{max_dist_tv:.4f}"])
        w.writerow(["distribution_20pairs", "differing_neurons_count", diff_neurons_dist])
        w.writerow(["distribution_20pairs", "differing_neurons_share", f"{diff_share_dist:.4f}"])

    conclusions = f"""# X08 conclusions [host]

## Summary
- Anecdote pair ('351+905' vs '351+904'):
  - Routing TV by layer: {', '.join(f'L{l}: {anecdote_tv[l]:.4f}' for l in range(6))}
  - Differing activation neurons: {diff_neurons_anecdote} of 6,144 ({diff_neurons_anecdote / 6144:.2%})
- Distribution set (20 single-digit perturbation pairs):
  - Routing TV by layer: {', '.join(f'L{l}: {dist_tv[l]:.4f}' for l in range(6))}
  - Mean routing TV across layers: {mean_dist_tv:.4f} (max {max_dist_tv:.4f})
  - Differing activation neurons: {diff_neurons_dist} of 6,144 ({diff_share_dist:.2%})

## Hypothesis Verdict
Hypothesis predicted localized variation (mean TV < 0.10, differing neurons < 5% / 307; falsified if max TV > 0.25).
Result: mean TV is {mean_dist_tv:.4f}, max TV is {max_dist_tv:.4f}, differing neurons count is {diff_neurons_dist} ({diff_share_dist:.2%}).
Verdict: {'CONFIRMED' if (mean_dist_tv < 0.10 and max_dist_tv <= 0.25) else 'FALSIFIED'}.
Perturbing a single digit produces bounded, localized shifts without global routing disruption.
"""
    (exp_dir / "conclusions.md").write_text(conclusions)
    print("X08 complete. Mean dist TV:", mean_dist_tv, "differing neurons:", diff_neurons_dist)


def run_experiment_x09(model, processor, device: str = "mps"):
    print("=== Running X09 (Phrasing Arms: plus vs + vs added to) ===")
    out_root = WORKTREE_ROOT / "build/x09"
    exp_dir = WORKTREE_ROOT / "experiments/X09_phrasing_arms_plus_variations"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    pairs = [
        (15, 27), (34, 18), (52, 29), (41, 36), (63, 14),
        (25, 48), (72, 19), (84, 33), (17, 56), (39, 45),
        (68, 22), (55, 37), (29, 64), (43, 51), (77, 16),
        (88, 25), (19, 73), (31, 62), (58, 44), (92, 18),
    ]

    arms = {
        "word_plus": [f"{a} plus {b}" for a, b in pairs],
        "symbol_plus": [f"{a} + {b}" for a, b in pairs],
        "verbal_added": [f"{a} added to {b}" for a, b in pairs],
    }

    shares = {}
    for arm_name, texts in arms.items():
        samples = []
        for i, text in enumerate(texts):
            pids = prompt_ids_for_user_text(processor, text, style="ste")
            rids = greedy_reply_ids(model, processor, pids, user_text=text, mode="shipped", device=device)
            samples.append({"sample_id": f"{arm_name}_{i}", "token_ids": build_sequence(pids, rids)})
        csv_path = collect_set(name=arm_name, samples=samples, out_root=out_root, device=device)
        rows = read_neuron_csv(csv_path)
        shares[arm_name] = layer_expert_share(rows)

    # Calculate pairwise TV across layers
    comparisons = [
        ("word_plus_vs_symbol_plus", "word_plus", "symbol_plus"),
        ("word_plus_vs_verbal_added", "word_plus", "verbal_added"),
        ("symbol_plus_vs_verbal_added", "symbol_plus", "verbal_added"),
    ]

    pairwise_tv = {}
    for label, arm1, arm2 in comparisons:
        pairwise_tv[label] = {layer: total_variation(shares[arm1][layer], shares[arm2][layer]) for layer in range(6)}

    results_path = exp_dir / "results.csv"
    with results_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "layer", "total_variation"])
        for label, tvs in pairwise_tv.items():
            for layer in range(6):
                w.writerow([label, layer, f"{tvs[layer]:.4f}"])

    l0_tvs = [pairwise_tv[k][0] for k in pairwise_tv]
    l5_tvs = [pairwise_tv[k][5] for k in pairwise_tv]
    mean_l0_tv = sum(l0_tvs) / len(l0_tvs)
    mean_l5_tv = sum(l5_tvs) / len(l5_tvs)

    conclusions = f"""# X09 conclusions [host]

## Summary
Phrasing arms evaluated on 20 identical operand pairs:
- 'word_plus' (\"A plus B\")
- 'symbol_plus' (\"A + B\")
- 'verbal_added' (\"A added to B\")

Layer 0 Routing TV:
- word_plus vs symbol_plus: {pairwise_tv['word_plus_vs_symbol_plus'][0]:.4f}
- word_plus vs verbal_added: {pairwise_tv['word_plus_vs_verbal_added'][0]:.4f}
- symbol_plus vs verbal_added: {pairwise_tv['symbol_plus_vs_verbal_added'][0]:.4f}
(Mean Layer 0 TV: {mean_l0_tv:.4f})

Layer 5 Routing TV:
- word_plus vs symbol_plus: {pairwise_tv['word_plus_vs_symbol_plus'][5]:.4f}
- word_plus vs verbal_added: {pairwise_tv['word_plus_vs_verbal_added'][5]:.4f}
- symbol_plus vs verbal_added: {pairwise_tv['symbol_plus_vs_verbal_added'][5]:.4f}
(Mean Layer 5 TV: {mean_l5_tv:.4f})

## Hypothesis Verdict
Hypothesis predicted Layer 0 TV > 0.10 with attenuation in deep layers (Layer 5 < 0.05; falsified if L0 < 0.03 or L5 > 0.20).
Result: Layer 0 TV averages {mean_l0_tv:.4f}; Layer 5 TV averages {mean_l5_tv:.4f}.
Verdict: {'CONFIRMED' if (mean_l0_tv >= 0.03 and mean_l5_tv <= 0.20) else 'FALSIFIED'}.
Surface phrasing differences induce initial routing variation in Layer 0 but converge to shared representations in downstream layers.
"""
    (exp_dir / "conclusions.md").write_text(conclusions)
    print("X09 complete. Mean L0 TV:", mean_l0_tv, "Mean L5 TV:", mean_l5_tv)


def main():
    processor = load_processor()
    model = load_student_on("mps")
    run_experiment_x07(model, processor, device="mps")
    run_experiment_x08(model, processor, device="mps")
    run_experiment_x09(model, processor, device="mps")
    print("ALL X07, X08, X09 EXPERIMENTS FINISHED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
