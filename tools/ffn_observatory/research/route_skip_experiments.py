"""Runner for X21, X22, X23, X24, X27, X28 [host]. Scores the 133 selection rows on the O1 raw path."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import sentencepiece as spm
import torch

from tools.ffn_observatory.research.route_override import (
    EnumeratedRoutes,
    ForcedExpert,
    RandomExpert,
    SecondChoice,
    SkipFfn,
    override_routes,
)
from tools.ffn_observatory.research.selection_baseline import (
    CHAT_TRAIN_PATH,
    _load_student,
    answer_correct_from_reply_ids,
    require_selection_size,
)
from train.stage3_dataset import (
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    generate_bot_reply_raw_without_calc_injection,
    gold_calc_result_from_reply,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

LAYER_COUNT = 6
EXPERT_COUNT = 4
DEVICE = "mps"
MAX_NEW_TOKENS = 45


def model_state_digest(model) -> str:
    """Parameter and buffer hash; flattens 0-dim tensors first (interventions.model_state_digest cannot)."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_everything():
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    chat = load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor)
    _, rows = split_selection_rows_out_of_training(chat)
    require_selection_size(len(rows))
    return _load_student(Path("build/S3-T19b/student_best.pt"), DEVICE), processor, rows


def score_row(model, processor, example, policies_for_prompt_length) -> bool:
    prompt_ids, gold_bot = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
    # One selection row has a 126-token prompt: its decode context is truncated to 128 after 2 tokens, so absolute
    # position policies (RandomExpert, suffix skip) see shifted positions for that row. Documented in each README.
    with override_routes(model, policies_for_prompt_length(len(prompt_ids))):
        reply_ids, _ = generate_bot_reply_raw_without_calc_injection(model, prompt_ids, device=DEVICE)
    return answer_correct_from_reply_ids(processor, reply_ids, gold_calc_result_from_reply(gold_bot))


def score(model, processor, rows, policy_factory) -> dict:
    before = model_state_digest(model)
    flags = [score_row(model, processor, example, policy_factory) for example in rows]
    if model_state_digest(model) != before:
        raise RuntimeError("model changed")
    return {"correct_rows": sum(flags), "total_rows": len(flags), "per_row": flags}


def run_arms(folder: str, arms: list[tuple[str, object]]) -> None:
    model, processor, rows = load_everything()
    results = []
    for name, policy_factory in arms:
        result = score(model, processor, rows, policy_factory)
        print(folder, name, result["correct_rows"], "/", result["total_rows"], flush=True)
        results.append((name, result))
    root = Path("experiments") / folder
    root.mkdir(parents=True, exist_ok=True)
    (root / "results.csv").write_text("arm,correct_rows,total_rows\n" + "".join(
        f"{n},{r['correct_rows']},{r['total_rows']}\n" for n, r in results))
    scratch = Path("build") / folder.split("_")[0].lower()
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "per_row.json").write_text(json.dumps({n: r["per_row"] for n, r in results}))


def constant(policies):
    return lambda _prompt_length: policies


def x00() -> None:
    run_arms("X00_baseline_check", [("no_override", constant({}))])


def x21() -> None:
    run_arms("X21_always_expert_e", [
        (f"expert_{e}", constant({layer: ForcedExpert(e) for layer in range(LAYER_COUNT)})) for e in range(EXPERT_COUNT)])


def x22() -> None:
    run_arms("X22_random_expert", [
        (f"seed_{s}", constant({layer: RandomExpert(s, EXPERT_COUNT, 128, layer) for layer in range(LAYER_COUNT)}))
        for s in (1, 2, 3)])


def x23() -> None:
    run_arms("X23_second_choice_expert", [
        ("second_choice_all_layers", constant({layer: SecondChoice() for layer in range(LAYER_COUNT)}))])


def x27() -> None:
    run_arms("X27_skip_one_layer_ffn", [(f"skip_layer_{layer}", constant({layer: SkipFfn(0)}))
                                        for layer in range(LAYER_COUNT)])


def x28() -> None:
    run_arms("X28_early_exit_suffix_layers_4_5", [
        ("skip_layers_4_5_suffix_only", lambda prompt_length: {4: SkipFfn(prompt_length), 5: SkipFfn(prompt_length)})])


@torch.no_grad()
def decode_batch(model, prompt_ids, prefix, combos, position, chunk=512):
    """Greedy-decode every combo in lockstep with its route combo forced at absolute ``position``."""
    finals = []
    sequence_forward_passes = 0
    for begin in range(0, combos.shape[0], chunk):
        part = combos[begin:begin + chunk]
        batch = part.shape[0]
        generated = [list(prefix) for _ in range(batch)]
        final = [None] * batch
        policies = {layer: EnumeratedRoutes(position, part[:, layer].to(DEVICE)) for layer in range(LAYER_COUNT)}
        with override_routes(model, policies):
            while any(f is None for f in final) and len(generated[0]) < MAX_NEW_TOKENS:
                context = torch.tensor([prompt_ids + g for g in generated], dtype=torch.long, device=DEVICE)
                next_ids = torch.argmax(model(context)[:, -1], dim=-1).tolist()
                sequence_forward_passes += batch
                for b, token in enumerate(next_ids):
                    if final[b] is None and token == END_TOKEN_ID:
                        final[b] = list(generated[b])
                    generated[b].append(token)  # tokens after <end> are never read
        finals.extend(f if f is not None else g for f, g in zip(final, generated, strict=True))
    return finals, sequence_forward_passes


def first_wrong_generated_position(generated, gold_ids) -> int:
    """First generated index departing from the gold calc expression, aligned at the first <calc> token.

    If the model never wrote <calc>, the position is where gold writes <calc>, clamped to the generated length."""
    if CALC_OPEN_ID not in gold_ids:
        raise ValueError("gold reply has no <calc> token")
    gold_expression = gold_ids[gold_ids.index(CALC_OPEN_ID):]
    if CALC_OPEN_ID not in generated:
        return min(gold_ids.index(CALC_OPEN_ID), len(generated))
    start = generated.index(CALC_OPEN_ID)
    for offset, token in enumerate(generated[start:]):
        if offset >= len(gold_expression) or token != gold_expression[offset]:
            return start + offset
    return len(generated)


def x24() -> None:
    model, processor, rows = load_everything()
    combos = torch.tensor(list(itertools.product(range(EXPERT_COUNT), repeat=LAYER_COUNT)), dtype=torch.long)
    if combos.shape != (4096, LAYER_COUNT):
        raise AssertionError("route enumeration is not 4^6")
    records = []
    total_sequence_passes = 0
    for index, example in enumerate(rows):
        prompt_ids, gold_bot = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
        gold_result = gold_calc_result_from_reply(gold_bot)
        reply_ids, _ = generate_bot_reply_raw_without_calc_injection(model, prompt_ids, device=DEVICE)
        if answer_correct_from_reply_ids(processor, reply_ids, gold_result):
            continue
        gold_encoded = processor.encode(gold_bot)
        if CALC_OPEN_ID not in gold_encoded or gold_result is None:
            records.append({"row": index, "wrong_generated_position": None, "route_sequence_index": None,
                            "fixing_combo_count": 0, "example_fixing_combos": [], "note": "no gold <calc> span"})
            print("X24 row", index, "no gold <calc> span", flush=True)
            continue
        wrong = first_wrong_generated_position(reply_ids, gold_encoded)
        # The forced position is the sequence index whose output predicts generated token `wrong`.
        route_position = len(prompt_ids) + wrong - 1
        finals, passes = decode_batch(model, prompt_ids, reply_ids[:wrong], combos, route_position)
        total_sequence_passes += passes
        fixing = [i for i, g in enumerate(finals) if answer_correct_from_reply_ids(processor, g, gold_result)]
        records.append({"row": index, "wrong_generated_position": wrong, "route_sequence_index": route_position,
                        "fixing_combo_count": len(fixing), "example_fixing_combos": combos[fixing[:5]].tolist()})
        print("X24 row", index, "wrong", wrong, "fixing", len(fixing), flush=True)
    scratch = Path("build/x24")
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "records.json").write_text(json.dumps({"records": records, "sequence_forward_passes": total_sequence_passes}))
    fixable = sum(r["fixing_combo_count"] > 0 for r in records)
    root = Path("experiments/X24_all_4096_routes_at_failure_position")
    (root / "results.csv").write_text(
        "arm,correct_rows,total_rows\n" f"failing_rows_fixable_by_some_route,{fixable},{len(records)}\n")
    print("X24 fixable", fixable, "of", len(records), "sequence forward passes", total_sequence_passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["x00", "x21", "x22", "x23", "x24", "x27", "x28"])
    {"x00": x00, "x21": x21, "x22": x22, "x23": x23, "x24": x24, "x27": x27, "x28": x28}[
        parser.parse_args().experiment]()
