"""X06: silent-neuron sets across 10 separate prompts [host]. Run: PYTHONPATH=$PWD python experiments/X06_.../run.py"""

import json
from itertools import combinations
from pathlib import Path

from tools.ffn_observatory.research import swarm_x_common as c

HERE = Path(__file__).parent
OUT = Path("build/x06")
PROMPTS = ["46 + 38", "what is 91 minus 27", "12 * 17", "845 divided by 5", "what is 302 plus 559",
           "73 times 6", "-150 + 480", "999 - 123", "64 / 8", "what is 218 plus 77"]

processor = c.load_processor()
model = c.load_student_on("mps")
records, sets, samples = [], [], []
for index, text in enumerate(PROMPTS):
    prompt_ids = c.prompt_ids_for_user_text(processor, text)
    generated = c.greedy_reply_ids(model, processor, prompt_ids, user_text=text, mode="shipped", device="mps")
    sequence = c.build_sequence(prompt_ids, generated)
    sample = {"sample_id": f"p{index:02d}", "token_ids": sequence, "group": "x06"}
    samples.append(sample)
    csv_path = c.collect_set(name=f"p{index:02d}", samples=[sample], out_root=OUT)
    silent = c.silent_neuron_set(c.read_neuron_csv(csv_path))
    sets.append(silent)
    records.append({"prompt": text, "reply": processor.decode(generated), "positions": len(sequence),
                    "silent_neurons": len(silent)})
pooled_csv = c.collect_set(name="pooled", samples=samples, out_root=OUT)
rows = c.read_neuron_csv(pooled_csv)
pooled_silent = c.silent_neuron_set(rows)
observed_total = len({(r["bank_identifier"], int(r["neuron_index"])) for r in rows if int(r["bank_opportunities"]) > 0})
intersection = set.intersection(*sets)
union = set.union(*sets)
mean_silent = sum(len(s) for s in sets) / len(sets)
pairwise = [c.jaccard(a, b) for a, b in combinations(sets, 2)]
summary = {
    "label": "[host]", "decode": "shipped_unconstrained_greedy", "prompts": records,
    "mean_silent_per_run": mean_silent, "silent_in_all_10": len(intersection), "silent_in_any": len(union),
    "ratio_intersection_over_mean": len(intersection) / mean_silent,
    "mean_pairwise_jaccard": sum(pairwise) / len(pairwise), "pooled_silent": len(pooled_silent),
    "pooled_observed_neurons": observed_total, "pooled_positions": sum(len(s["token_ids"]) for s in samples),
    "pooled_subset_of_intersection": pooled_silent <= intersection,
}
(HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "prompts"}, indent=2))
for r in records:
    print(r)
