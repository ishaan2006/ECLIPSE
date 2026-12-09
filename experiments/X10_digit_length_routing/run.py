"""X10: routing and saturation vs number length [host]."""

import json
import random
from pathlib import Path

from tools.ffn_observatory.research import swarm_x_common as c

HERE = Path(__file__).parent
OUT = Path("build/x10")
random.seed(20261114)
processor = c.load_processor()
model = c.load_student_on("mps")


def number_with_digits(digits: int) -> int:
    return random.randint(10 ** (digits - 1) if digits > 1 else 1, 10**digits - 1)


samples_by_length, texts = {}, {}
for digits in range(1, 6):
    samples, listing = [], []
    for index in range(20):
        text = f"{number_with_digits(digits)} + {number_with_digits(digits)}"
        prompt_ids = c.prompt_ids_for_user_text(processor, text)
        generated = c.greedy_reply_ids(model, processor, prompt_ids, user_text=text, mode="shipped", device="mps")
        samples.append({"sample_id": f"d{digits}_{index:02d}", "token_ids": c.build_sequence(prompt_ids, generated),
                        "group": f"d{digits}"})
        listing.append({"prompt": text, "reply": processor.decode(generated)})
    samples_by_length[digits], texts[digits] = samples, listing


def collect(name, samples):
    return c.read_neuron_csv(c.collect_set(name=name, samples=samples, out_root=OUT))


def stats(rows):
    return {"share": c.layer_expert_share(rows), "sat": c.layer_saturation_rate(rows),
            "act": c.layer_mean_activation_rate(rows)}


results = {d: stats(collect(f"len{d}", s)) for d, s in samples_by_length.items()}
halves = {}
for d in (1, 5):
    halves[d] = [stats(collect(f"len{d}_half{h}", samples_by_length[d][h * 10:(h + 1) * 10])) for h in (0, 1)]

layers = sorted(results[1]["share"])
table = []
for layer in layers:
    tv_15 = c.total_variation(results[1]["share"][layer], results[5]["share"][layer])
    floor = max(c.total_variation(h[0]["share"][layer], h[1]["share"][layer]) for h in halves.values())
    sat_diff = abs((results[5]["sat"][layer] or 0) - (results[1]["sat"][layer] or 0))
    sat_floor = max(abs((h[0]["sat"][layer] or 0) - (h[1]["sat"][layer] or 0)) for h in halves.values())
    table.append({"layer": layer, "tv_1_vs_5": tv_15, "tv_split_half_floor_max": floor,
                  "tv_exceeds_2x_floor": tv_15 > 2 * floor, "sat_1": results[1]["sat"][layer],
                  "sat_5": results[5]["sat"][layer], "sat_abs_diff": sat_diff, "sat_split_half_floor_max": sat_floor,
                  "sat_exceeds_2x_floor": sat_diff > 2 * sat_floor,
                  "act_by_length": {d: results[d]["act"][layer] for d in results},
                  "sat_by_length": {d: results[d]["sat"][layer] for d in results},
                  "tv_adjacent_lengths": [c.total_variation(results[d]["share"][layer], results[d + 1]["share"][layer])
                                          for d in range(1, 5)]})
summary = {"label": "[host]", "decode": "shipped_unconstrained_greedy", "prompts_per_length": 20, "per_layer": table,
           "routing_hypothesis_survives": any(r["tv_exceeds_2x_floor"] for r in table),
           "saturation_hypothesis_survives": any(r["sat_exceeds_2x_floor"] for r in table),
           "sample_replies": {d: texts[d][:4] for d in texts}}
(HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
for r in table:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("act_by_length", "sat_by_length", "tv_adjacent_lengths")})
print(summary["routing_hypothesis_survives"], summary["saturation_hypothesis_survives"])
for d in texts:
    print(d, texts[d][:3])
