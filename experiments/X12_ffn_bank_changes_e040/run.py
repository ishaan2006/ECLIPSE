"""X12: what E040a/E040b changed inside the FFN banks [host]."""

import json
from pathlib import Path

import torch

from tools.ffn_observatory.research import swarm_x_common as c
from tools.ffn_observatory.research.selection_baseline import CHAT_TRAIN_PATH
from train.stage3_dataset import (
    build_prompt_before_last_bot_turn,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

HERE = Path(__file__).parent
OUT = Path("build/x12")
CHECKPOINTS = {
    "student": Path("build/S3-T19b/student_best.pt"),
    "e040a_step250": Path("build/E040a/attempt02/step_250.pt"),
    "e040a_step300": Path("build/E040a/attempt02/step_300.pt"),
    "e040b_candidate": Path("build/E040b/candidate.pt"),
    "e040b_random_control": Path("build/E040b/random_control/candidate.pt"),
}
processor = c.load_processor()
model = c.load_student_on("mps")
_, rows = split_selection_rows_out_of_training(load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor))
samples = []
for index, example in enumerate(rows):
    prompt_ids, _ = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
    text = example.raw_conversation["turns"][-2]["text"]
    generated = c.greedy_reply_ids(model, processor, prompt_ids, user_text=text, mode="shipped", device="mps")
    samples.append({"sample_id": f"sel{index:03d}", "token_ids": c.build_sequence(prompt_ids, generated)})
del model


def state(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]


def ffn_weight_change(base, other):
    """Relative L2 change and squared change per (layer, expert) unit over up+down weights, plus router per layer."""
    units, routers = {}, {}
    for key, tensor in base.items():
        if not key.startswith("mlps.") or not key.endswith(".weight"):
            continue
        parts = key.split(".")
        layer = int(parts[1])
        delta = (other[key].float() - tensor.float())
        if parts[2] == "router":
            routers[layer] = {"sq_change": float(delta.pow(2).sum()), "sq_base": float(tensor.float().pow(2).sum())}
        else:
            expert = f"layer:{layer}/expert:{parts[3]}"
            entry = units.setdefault(expert, {"sq_change": 0.0, "sq_base": 0.0})
            entry["sq_change"] += float(delta.pow(2).sum())
            entry["sq_base"] += float(tensor.float().pow(2).sum())
    return units, routers


base_state = state(CHECKPOINTS["student"])
base_stats = None
results = {}
for name, path in CHECKPOINTS.items():
    rows_ = c.read_neuron_csv(c.collect_set(name=name, samples=samples, out_root=OUT, checkpoint=path))
    stats = {"share": c.layer_expert_share(rows_), "act": c.layer_mean_activation_rate(rows_),
             "silent": c.silent_neuron_set(rows_),
             "neuron_counts": {(r["bank_identifier"], int(r["neuron_index"])): int(r["activation_count"]) for r in rows_}}
    if name == "student":
        base_stats = stats
        continue
    units, routers = ffn_weight_change(base_state, state(path))
    total_sq = sum(u["sq_change"] for u in units.values())
    ranked = sorted(units.items(), key=lambda kv: -kv[1]["sq_change"])
    top3 = sum(v["sq_change"] for _, v in ranked[:3])
    changed_neurons = sum(1 for k, v in stats["neuron_counts"].items() if v != base_stats["neuron_counts"][k])
    results[name] = {
        "identical_weights_to_student": total_sq == 0.0 and all(r["sq_change"] == 0.0 for r in routers.values()),
        "total_sq_ffn_expert_change": total_sq,
        "relative_l2_change_all_expert_weights": (total_sq / sum(u["sq_base"] for u in units.values())) ** 0.5,
        "top3_units": [{"unit": k, "share_of_sq_change": (v["sq_change"] / total_sq if total_sq else None)} for k, v in ranked[:3]],
        "top3_share": (top3 / total_sq if total_sq else None),
        "router_relative_l2_change_by_layer": {l: (r["sq_change"] / r["sq_base"]) ** 0.5 for l, r in sorted(routers.items())},
        "routing_tv_by_layer": {l: c.total_variation(base_stats["share"][l], stats["share"][l]) for l in sorted(stats["share"])},
        "neurons_with_changed_activation_count": changed_neurons,
        "silent_neurons": len(stats["silent"]), "student_silent_neurons": len(base_stats["silent"]),
    }
    r = results[name]
    r["routing_condition_falsified"] = any(v >= 0.05 for v in r["routing_tv_by_layer"].values())
    r["concentration_condition_falsified"] = bool(r["top3_share"] is not None and r["top3_share"] >= 0.40)
summary = {"label": "[host]", "rows": len(samples), "checkpoints": {k: str(v) for k, v in CHECKPOINTS.items()},
           "results": results}
(HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(results, indent=1, sort_keys=True))
