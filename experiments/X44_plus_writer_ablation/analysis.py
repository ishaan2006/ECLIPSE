"""X44 [host]: ablate top direct writers of "+" and measure P("+") at gold "+" positions."""
import hashlib
import json
import random
from contextlib import contextmanager
from pathlib import Path

import sentencepiece as spm
import torch

from tools.ffn_observatory.research.selection_baseline import (
    CHAT_TRAIN_PATH,
    _load_student,
    require_selection_size,
)
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DEVICE = "mps"


def model_state_digest(m):
    # local digest: tools/ffn_observatory/interventions.model_state_digest fails on 0-dim int buffers (frozen_shift)
    d = hashlib.sha256()
    for name, v in sorted(m.state_dict().items()):
        d.update(name.encode())
        d.update(v.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return d.hexdigest()


processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
_, rows = split_selection_rows_out_of_training(load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor))
require_selection_size(len(rows))
model = _load_student(ROOT / "build/S3-T19b/student_best.pt", DEVICE)
digest_before = model_state_digest(model)
bot = processor.piece_to_id("<bot>")
open_id = processor.piece_to_id("<calc>")
close_id = processor.piece_to_id("</calc>")
plus_ids = {i for i in range(processor.get_piece_size()) if processor.id_to_piece(i) in ("+", "▁+")}
assert plus_ids, "no plus piece"

sequences = []  # (ids up to </calc>, plus target indices, other target indices)
for example in rows:
    ids = list(example.token_ids)
    last_bot = max(i for i, t in enumerate(ids) if t == bot)
    o = next((i for i in range(last_bot, len(ids)) if ids[i] == open_id), None)
    if o is None:
        continue
    c = next((i for i in range(o, len(ids)) if ids[i] == close_id), None)
    if c is None:
        continue
    span = range(o + 1, c + 1)
    sequences.append((ids[: c + 1], [j for j in span if ids[j] in plus_ids], [j for j in span if ids[j] not in plus_ids]))
plus_positions = sum(len(s[1]) for s in sequences)
assert plus_positions > 0

# Direct writer score per (layer, expert, neuron): (down column * final norm gain) . (class row + token row) of "+" piece.
head_c, head_t = model.class_head, model.token_head
gain = model.final_norm.weight.detach()
def dequant(layer):
    codes, shift = layer.quantized_int8_weight_and_shift()
    return (codes / float(1 << shift)).detach()
Wc, Wt = dequant(head_c), dequant(head_t)
plus_id = min(plus_ids)
head_row = torch.stack([Wc[i // 32] + Wt[i] for i in sorted(plus_ids)]).mean(0)
scores = []
for layer_index, mlp in enumerate(model.mlps):
    for expert, down in enumerate(mlp.down):
        W = dequant(down)  # [width, routed_units]
        direct = ((W * gain[:, None]) * head_row[:, None]).sum(0)
        for n in range(W.shape[1]):
            scores.append((float(direct[n]), layer_index, expert, n))
scores.sort(reverse=True)
pool = [(l, e, n) for _, l, e, n in scores]


@contextmanager
def ablate(neurons):
    by_bank = {}
    for l, e, n in neurons:
        by_bank.setdefault((l, e), []).append(n)
    handles = []
    for (l, e), idx in by_bank.items():
        index_tensor = torch.tensor(idx, device=DEVICE)
        def hook(_m, inputs, index_tensor=index_tensor):
            h = inputs[0].clone()
            h[..., index_tensor] = 0
            return (h, *inputs[1:])
        handles.append(model.mlps[l].down[e].register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def measure(neurons):
    plus_probs, other_gold = [], []
    ctx = ablate(neurons) if neurons else ablate([])
    with ctx:
        for ids, plus_idx, other_idx in sequences:
            probs = torch.softmax(model(torch.tensor([ids], device=DEVICE))[0].float(), -1).cpu()
            plus_probs += [float(sum(probs[j - 1, p] for p in plus_ids)) for j in plus_idx]
            other_gold += [float(probs[j - 1, ids[j]]) for j in other_idx]
    return sum(plus_probs) / len(plus_probs), sum(other_gold) / len(other_gold)


baseline_plus, baseline_other = measure([])
result = {"label": "[host]", "plus_positions": plus_positions, "plus_piece_ids": sorted(plus_ids),
          "baseline_mean_p_plus": baseline_plus, "baseline_mean_p_gold_other": baseline_other, "arms": {}}
rng = random.Random(20261114)
for k in (5, 20):
    top = measure(pool[:k])
    randoms = [measure(rng.sample(pool, k)) for _ in range(10)]
    mean_rand_plus = sum(r[0] for r in randoms) / 10
    mean_rand_other = sum(r[1] for r in randoms) / 10
    result["arms"][f"k{k}"] = {
        "top_mean_p_plus": top[0], "top_relative_drop": 1 - top[0] / baseline_plus,
        "top_mean_p_gold_other": top[1], "top_other_relative_change": top[1] / baseline_other - 1,
        "random_mean_p_plus": mean_rand_plus, "random_relative_drop": 1 - mean_rand_plus / baseline_plus,
        "random_other_relative_change": mean_rand_other / baseline_other - 1,
        "top_neurons_layer_expert_neuron": pool[:min(k, 5)],
    }
assert model_state_digest(model) == digest_before
a20 = result["arms"]["k20"]
result["P_top20_drop_at_least_30pct"] = a20["top_relative_drop"] >= 0.30
result["falsified"] = a20["top_relative_drop"] < 0.10 or (a20["top_relative_drop"] - a20["random_relative_drop"]) < 0.15
(OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
lines = ["arm,metric,value"]
lines += [f"baseline,mean_p_plus,{baseline_plus}", f"baseline,mean_p_gold_other,{baseline_other}"]
for arm, d in result["arms"].items():
    for key, value in d.items():
        if isinstance(value, float):
            lines.append(f"{arm},{key},{value}")
(OUT / "results.csv").write_text("\n".join(lines) + "\n")
print(json.dumps(result, indent=2))
