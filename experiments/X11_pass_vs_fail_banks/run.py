"""X11: pass vs fail selection rows, FFN bank comparison with shuffled-label noise floor [host]."""

import json
import random
from pathlib import Path

from tools.ffn_observatory.research import swarm_x_common as c
from tools.ffn_observatory.research.selection_baseline import CHAT_TRAIN_PATH
from train.stage3_dataset import (
    build_prompt_before_last_bot_turn,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

HERE = Path(__file__).parent
OUT = Path("build/x11_run2")  # run1 aborted: a 148-token sequence exceeded max_seq_len; fixed by left-truncating to 128
O1 = Path("experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl")
o1_rows = [json.loads(line) for line in O1.read_text().splitlines()]
processor = c.load_processor()
model = c.load_student_on("mps")
_, rows = split_selection_rows_out_of_training(load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor))
if len(rows) != 133:
    raise AssertionError(len(rows))

samples, passed, reply_matches = [], [], 0
for index, example in enumerate(rows):
    prompt_ids, _ = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
    text = example.raw_conversation["turns"][-2]["text"]
    generated = c.greedy_reply_ids(model, processor, prompt_ids, user_text=text, mode="shipped", device="mps")
    reply = processor.decode([t for t in generated if t != c.END_TOKEN_ID])
    reply_matches += reply == o1_rows[index]["output"]
    samples.append({"sample_id": f"sel{index:03d}", "token_ids": c.build_sequence(prompt_ids, generated)})
    passed.append(bool(o1_rows[index]["verdict"]["numerical_correct"]))
n_pass = sum(passed)
print("pass", n_pass, "reply identical to O1 output", reply_matches)
if reply_matches != 133:
    raise AssertionError(f"decode did not reproduce O1 records exactly: {reply_matches}/133")


def stats(name, subset):
    rows_ = c.read_neuron_csv(c.collect_set(name=name, samples=subset, out_root=OUT))
    return {"share": c.layer_expert_share(rows_), "act": c.layer_mean_activation_rate(rows_),
            "silent": c.silent_neuron_set(rows_)}


pass_stats = stats("pass", [s for s, p in zip(samples, passed) if p])
fail_stats = stats("fail", [s for s, p in zip(samples, passed) if not p])
layers = sorted(pass_stats["share"])
shuffles = []
for seed in range(5):
    order = list(range(133))
    random.Random(1000 + seed).shuffle(order)
    first = [samples[i] for i in order[:n_pass]]
    second = [samples[i] for i in order[n_pass:]]
    a, b = stats(f"shuf{seed}_a", first), stats(f"shuf{seed}_b", second)
    shuffles.append({layer: {"tv": c.total_variation(a["share"][layer], b["share"][layer]),
                             "act_diff": abs(a["act"][layer] - b["act"][layer])} for layer in layers})
table = []
for layer in layers:
    tv = c.total_variation(pass_stats["share"][layer], fail_stats["share"][layer])
    act = abs(pass_stats["act"][layer] - fail_stats["act"][layer])
    tv_floor = max(s[layer]["tv"] for s in shuffles)
    act_floor = max(s[layer]["act_diff"] for s in shuffles)
    table.append({"layer": layer, "tv_pass_vs_fail": tv, "tv_shuffle_max": tv_floor, "tv_exceeds": tv > tv_floor,
                  "act_rate_pass": pass_stats["act"][layer], "act_rate_fail": fail_stats["act"][layer],
                  "act_diff": act, "act_diff_shuffle_max": act_floor, "act_exceeds": act > act_floor})
summary = {"label": "[host]", "decode": "shipped_unconstrained_greedy", "rows": 133, "pass": n_pass,
           "fail": 133 - n_pass, "o1_reply_identical": reply_matches, "per_layer": table,
           "silent_pass": len(pass_stats["silent"]), "silent_fail": len(fail_stats["silent"]),
           "routing_hypothesis_survives": any(t["tv_exceeds"] for t in table),
           "activation_rule_survives": any(t["act_exceeds"] for t in table)}
(HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
for t in table:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})
print(summary["routing_hypothesis_survives"], summary["activation_rule_survives"], summary["silent_pass"], summary["silent_fail"])
