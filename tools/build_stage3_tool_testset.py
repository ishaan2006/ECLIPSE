#!/usr/bin/env python3
"""Build the locked Stage 3 tool test set (test_v1).

    python -m tools.build_stage3_tool_testset            # writes golden/stage3_toolset/
    python -m tools.build_stage3_tool_testset --dry-run  # builds and checks, writes nothing

Every row is built backward from a chosen answer (tools/stage3_testset_oracle.py never imports reference/), then run
through the reference tools, and the two must agree or the build stops. Rows whose prompt matches any existing
training or eval row (by normalized hash) are redrawn. Python 3.10 compatible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage3_chat_runtime import CONTEXT_TOKEN_CAP, REPLY_TOKEN_CAP
from reference.stage3_tool_constraint import allowed_numbers_for_context, span_text_is_accepted
from reference.stage3_tools import canonical_call, run_tool_span, split_tool_span
from tools import (  # noqa: F401  (register templates)
    stage3_testset_templates2,
    stage3_testset_templates3,
    stage3_testset_templates4,
    stage3_testset_templates5,
)
from tools.ffn_observatory.research.probe_split import all_user_turn_hashes, prompt_hash
from tools.stage3_testset_oracle import check_oracle, first_wrong_line
from tools.stage3_testset_templates import REGISTRY, Template
from tools.stage3_testset_templates3 import REFUSAL_AFTER_TAG, REFUSAL_TEXT

VERSION = "test_v4"
RNG_NAMESPACE = "test_v1"  # v2 and v3 change only some rows, so every other row keeps its v1 draw
SEED = 20261117
TOKENIZER = None
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "golden/stage3_toolset"
DATA_DIRECTORY = REPOSITORY_ROOT / "datasets/stage3_chat"
MINIMUM_LOCKED_CALL_LENGTH = 7
DISTRACTOR_BASES = ("A01", "A03", "A05", "L02", "L04", "L07", "Q01", "S01", "L05")
DISTRACTOR_CLAUSES = (("it is march {n}.", 1, 28), ("the shop opens at {n} o'clock.", 7, 11), ("room {n} is down the hall.", 12, 98),
                      ("this is problem number {n}.", 2, 30), ("the bus was {n} minutes late.", 3, 40))
CASED_SHARE = 0.2
STYLE_TOKEN = "ste"  # reply-style control token; all test rows run under it
TOKENIZER_MODEL = REPOSITORY_ROOT / "datasets/stage3_tok_v1/tok_v1.model"
CONTEXT_MARGIN = 8  # whole conversation must fit CONTEXT_TOKEN_CAP minus this
_CALC_PATTERN = re.compile(r"^(.*?)(<calc>.*?</calc>)(.*)$", re.DOTALL)
EXTRA_PROMPT_HASH_FILES = ("eval_prompt_hashes.txt",)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def existing_hashes() -> tuple[set[str], int]:
    """Normalized prompt hashes of every row already in datasets/stage3_chat plus the stored eval hash list."""
    hashes: set[str] = set()
    rows = 0
    for path in sorted(DATA_DIRECTORY.rglob("*.jsonl")):
        if "stage3_toolset" in str(path):
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    hashes.update(all_user_turn_hashes(row))
                    rows += 1
                except (ValueError, KeyError, TypeError):
                    continue
    for name in EXTRA_PROMPT_HASH_FILES:
        path = REPOSITORY_ROOT / name
        if path.is_file():
            hashes.update(line.strip() for line in path.read_text().splitlines() if len(line.strip()) == 64)
    return hashes, rows


def load_tokenizer():
    try:
        import sentencepiece
    except ImportError as error:  # pragma: no cover
        raise SystemExit("sentencepiece is required to measure token budgets: pip install sentencepiece") from error
    return sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER_MODEL))


# The runtime spends the 45-token reply cap on injected result tokens too. The locked test set (test_v4) was drawn without counting
# them, so its token numbers stay as they are; the training builder turns this on so no training reply is longer than the cap allows.
INCLUDE_INJECTED_IN_REPLY_BUDGET = False


def token_budget(tokenizer, turns: list[dict], gold: dict) -> tuple[int, int, int]:
    """(total context tokens, generated reply tokens, unknown token count), segmented as the training encoder does:
    style token, `<user>TEXT`, `<bot>`, bot text, `<calc>EXPR</calc>`, injected result, `<end>`."""
    def n(segment: str) -> tuple[int, int]:
        ids = tokenizer.encode(segment)
        return len(ids), sum(1 for i in ids if i == tokenizer.unk_id())
    total = unknown = 0
    generated = 0
    count, unk = n(f"<{STYLE_TOKEN}>")
    total += count
    unknown += unk
    for index, turn in enumerate(turns):
        last = index == len(turns) - 1
        if turn["role"] == "user":
            count, unk = n("<user>" + turn["text"])
            total += count
            unknown += unk
            count, unk = n("<bot>")
            total += count
            continue
        match = _CALC_PATTERN.match(turn["text"])
        if match:
            prefix, calc, rest = match.groups()
            result = gold.get("result_text", "") if last else ""
            if result and rest.startswith(result):
                rest_segments = [result, rest[len(result):]]
            else:
                rest_segments = [rest]
            generated_parts = [prefix, calc, *(rest_segments if INCLUDE_INJECTED_IN_REPLY_BUDGET else rest_segments[-1:])]
            segments = [prefix, calc, *rest_segments]
        else:
            segments = [turn["text"]]
            generated_parts = [turn["text"]]
        segments = [x for x in segments if x] + ["<end>"]
        for segment in segments:
            count, unk = n(segment)
            total += count
            unknown += unk
        if last:
            generated = sum(n(x)[0] for x in generated_parts if x) + n("<end>")[0]
    return total, generated, unknown


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def apply_case(rng: random.Random, case: dict) -> str:
    if case["kind"] == "typed" or rng.random() >= CASED_SHARE:
        return "lower"
    prompt = case["prompt"]
    case["prompt"] = prompt[0].upper() + prompt[1:] + ("" if prompt[-1] in ".?!" else rng.choice(["?", "."]))
    return "cased"


def previous_result(history: list[tuple[str, str]]):
    """The result ``ans`` refers to: the last tool call written in the earlier turns."""
    for _, bot in reversed(history):
        calls = re.findall(r"<calc>(.*?)</calc>", bot)
        if calls:
            return run_tool_span(calls[-1])
    return None


def call_is_writable(call: str, case: dict) -> bool:
    """True when the decode constraint lets the model write ``call`` after this conversation (numbers come from the
    prompt, earlier turns and their results, or the constants)."""
    context = "\n".join([*(t for pair in case.get("history", []) for t in pair), case["prompt"]])
    return span_text_is_accepted(call, allowed_numbers_for_context(context), ans_available="<calc>" in context)


def run_call(case: dict) -> tuple[str, str, bool, str]:
    call = canonical_call(case["call"])
    previous = previous_result(case.get("history", [])) if re.search(r"(?<![a-z])ans(?![a-z])", call) else None
    result = run_tool_span(call, previous)
    if result.code != "OK":
        raise ValueError(f"{case['call']!r} -> {result.code}")
    problem = check_oracle(case["oracle"], result.injected_text, result.approx)
    if problem:
        raise ValueError(f"{call!r}: {problem}")
    return split_tool_span(call)[0], result.injected_text, result.approx, call


def finish_case(template_id: str, case: dict, rng: random.Random) -> dict | None:
    """Verify one drawn case and turn it into a row body. Returns None to ask for a redraw."""
    kind = case["kind"]
    gold: dict = {"behavior": kind, "path": case.get("path", "model")}
    history = [{"role": "user", "text": u} if i % 2 == 0 else {"role": "bot", "text": b}
               for u, b in case.get("history", []) for i in (0, 1)]
    if kind in ("tool", "typed", "mixed", "followup"):
        tool, injected, approx, call = run_call(case)
        case["call"] = call
        if not call_is_writable(call, case):
            raise ValueError(f"{template_id}: the constraint would not let the model write {call!r} for {case['prompt']!r}")
        for value in case.get("final_values", []):
            if value not in case["tail"] and value not in injected:
                raise ValueError(f"{template_id}: final value {value!r} in neither tail {case['tail']!r} nor result {injected!r}")
        bot = f"<calc>{case['call']}</calc>{injected}{case['tail']}"
        if kind == "mixed":
            bot = f"{case['greeting_reply']} {bot}"
        gold.update(calls=[{"tool": tool, "code": call}], result_text=injected, result_approx=approx,
                    oracle=case["oracle"], final_values=case.get("final_values", []), forbidden_final=case.get("forbidden_final", []))
        if kind == "mixed":
            gold["greeting_reply"] = case["greeting_reply"]
        if kind == "followup":
            gold.update(followup_kind=case["followup_kind"], previous_result=case["previous_result"])
        if "distractors" in case:
            gold["distractors"] = case["distractors"]
            if numbers_in(case["call"]) & set(case["distractors"]) or numbers_in(injected) & set(case["distractors"]):
                return None
    elif kind in ("refuse", "tool_refuse"):
        probe_call = canonical_call(case["probe_call"]) if case.get("probe_call") else None
        probe = None
        if probe_call:
            probe = run_tool_span(probe_call, previous_result(case.get("history", [])))
            if probe.code == "OK":
                return None  # the reference tools can answer this, so it is not out of scope
        if kind == "tool_refuse" and probe is not None and call_is_writable(probe_call, case):
            # try then refuse: the model writes the call, the tool answers with a reason tag, the model words the refusal
            reply = REFUSAL_AFTER_TAG.get(probe.tag, REFUSAL_AFTER_TAG["other"]) if probe.code != "SYNTAX" else REFUSAL_AFTER_TAG["syntax"]
            bot = f"<calc>{probe_call}</calc>{probe.injected_text} {reply}"
            gold.update(behavior="tool_refuse", calls=[{"tool": split_tool_span(probe_call)[0], "code": probe_call}],
                        result_text=probe.injected_text, result_code=probe.code, result_tag=probe.tag, reason=case["reason"],
                        oos_kind=case["oos_kind"], reply_text=reply)
        else:
            if probe_call:
                gold["probe_call"] = probe_call
                gold["probe_result_code"] = probe.code
            gold["behavior"] = "refuse"
            bot = REFUSAL_TEXT[case["reason"]]
            gold.update(reason=case["reason"], oos_kind=case["oos_kind"], must_not_call_tool=True)
    elif kind == "ask":
        bot = case["ask_text"]
        gold.update(ask_slot=case["ask_slot"], must_not_call_tool=True)
    elif kind == "chat":
        bot = case["reply"]
        gold.update(chat_kind=case["chat_kind"], reply_regex_any=case["reply_regex_any"], must_not_call_tool=True,
                    answer_required=case.get("answer_required", False))
    elif kind == "check":
        wrong = first_wrong_line(case["check_family"], case["lines"])
        if wrong != case["first_wrong_line"]:
            raise ValueError(f"{template_id}: planted error mismatch {case['lines']} {wrong} vs {case['first_wrong_line']}")
        bot = "All steps are correct." if wrong is None else f"Step {wrong} is wrong."
        gold.update(check_family=case["check_family"], lines=case["lines"], first_wrong_line=wrong, requires="line checker (not built)")
    else:
        raise ValueError(f"unknown kind {kind}")
    return {"history": history, "bot": bot, "gold": gold}


def draw_rows(template: Template, rng: random.Random, seen: set[str], blocked: set[str], dropped: Counter, category: str | None = None,
             template_id: str | None = None, base_count: int | None = None, wrap=None) -> list[dict]:
    rows: list[dict] = []
    attempts = 0
    wanted = base_count if base_count is not None else template.count
    tid = template_id or template.id
    while len(rows) < wanted and attempts < max(400, wanted * 3):
        attempts += 1
        case = template.build(rng)
        if wrap is not None:
            case = wrap(rng, case)
            if case is None:
                continue
        first_user = case["history"][0][0] if case.get("history") else case["prompt"]
        key = "\n".join(t.lower().rstrip("?.! ") for t in [u for u, _ in case.get("history", [])] + [case["prompt"]])
        digest = prompt_hash(first_user)
        if key in seen:
            dropped["duplicate_in_test_set"] += 1
            continue
        if digest in blocked:
            dropped["overlaps_existing_data"] += 1
            continue
        prompt_case = apply_case(rng, case)
        body = finish_case(tid, case, rng)
        if body is None:
            dropped["redrawn_by_check"] += 1
            continue
        turns_now = body["history"] + [{"role": "user", "text": case["prompt"]}, {"role": "bot", "text": body["bot"]}]
        total, generated, unknown = token_budget(TOKENIZER, turns_now, body["gold"])
        if unknown and body["gold"]["path"] != "front_end":
            raise ValueError(f"{tid}: unknown tokens in {case['prompt']!r}")
        if total > CONTEXT_TOKEN_CAP - CONTEXT_MARGIN or generated > REPLY_TOKEN_CAP:
            dropped[f"over_token_budget:{tid}"] += 1
            continue
        body["gold"]["tokens"] = {"context_total": total, "generated_reply": generated, "unknown_tokens": unknown}
        seen.add(key)
        blocked.add(digest)
        turns = body["history"] + [{"role": "user", "text": case["prompt"]}, {"role": "bot", "text": body["bot"]}]
        rows.append({"id": f"{category or template.category}-{tid}-{len(rows) + 1:02d}", "split": VERSION,
                     "tier": "held_out_phrasing" if template.held_out else "in_distribution",
                     "category": category or template.category, "subcategory": template.subcategory, "template_id": tid,
                     "style": STYLE_TOKEN, "prompt_case": prompt_case, "turns": turns, "gold": body["gold"]})
    if len(rows) < wanted:
        dropped[f"short:{tid}"] += wanted - len(rows)
    return rows


def distractor_wrap(rng: random.Random, case: dict) -> dict | None:
    clause, low, high = rng.choice(DISTRACTOR_CLAUSES)
    used = numbers_in(case["prompt"])
    n = str(rng.randint(low, high))
    if n in used:
        return None
    case = dict(case)
    case["prompt"] = clause.format(n=n) + " " + case["prompt"]
    case["distractors"] = [n]
    return case


def build() -> tuple[list[dict], dict]:
    global TOKENIZER
    TOKENIZER = load_tokenizer()
    blocked, existing_rows = existing_hashes()
    existing_count = len(blocked)
    seen: set[str] = set()
    dropped: Counter = Counter()
    rows: list[dict] = []
    for template in REGISTRY:
        rng = random.Random(f"{RNG_NAMESPACE}:{SEED}:{template.id}")
        rows.extend(draw_rows(template, rng, seen, blocked, dropped))
    by_id = {t.id: t for t in REGISTRY}
    for base in DISTRACTOR_BASES:
        rng = random.Random(f"{RNG_NAMESPACE}:{SEED}:D-{base}")
        t = by_id[base]
        rows.extend(draw_rows(t, rng, seen, blocked, dropped, category="distractor_word", template_id=f"D-{base}", base_count=3,
                              wrap=distractor_wrap))
    info = {"existing_rows_hashed": existing_rows, "existing_unique_prompt_hashes": existing_count, "dropped": dict(dropped)}
    return rows, info


def conversation_hash(user_texts: list[str]) -> str:
    return hashlib.sha256("\n".join(prompt_hash(t) for t in user_texts).encode()).hexdigest()


def locked_hashes(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Single-turn rows lock their prompt. Multi-turn rows lock the first user turn and the whole conversation, so the
    short follow-up phrase on its own ("what is half of that") stays usable in training."""
    prompts: set[str] = set()
    calls: set[str] = set()
    for row in rows:
        users = [t["text"] for t in row["turns"] if t["role"] == "user"]
        prompts.add(prompt_hash(users[0]))
        if len(users) > 1:
            prompts.add(conversation_hash(users))
        else:
            prompts.add(prompt_hash(users[-1]))
        for call in row["gold"].get("calls", []):
            code = call["code"].replace(" ", "")
            if len(code) >= MINIMUM_LOCKED_CALL_LENGTH:
                calls.add(hashlib.sha256(code.encode()).hexdigest())
    return sorted(prompts), sorted(calls)


def manifest_for(rows: list[dict], info: dict, file_hashes: dict[str, str]) -> dict:
    reference_files = ["reference/stage3_tool_math.py", "reference/stage3_tools.py", "reference/stage3_tool_constraint.py"]
    generator_files = ["tools/build_stage3_tool_testset.py", "tools/stage3_testset_oracle.py", "tools/stage3_testset_templates.py",
                       "tools/stage3_testset_templates2.py", "tools/stage3_testset_templates3.py", "tools/stage3_testset_templates4.py",
                       "tools/stage3_testset_templates5.py"]
    held_out = sorted({t.id for t in REGISTRY if t.held_out})
    return {
        "version": VERSION, "seed": SEED, "rows": len(rows),
        "counts_by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
        "counts_by_tier": dict(sorted(Counter(r["tier"] for r in rows).items())),
        "counts_by_behavior": dict(sorted(Counter(r["gold"]["behavior"] for r in rows).items())),
        "counts_by_prompt_case": dict(sorted(Counter(r["prompt_case"] for r in rows).items())),
        "token_limits": {"context_cap": CONTEXT_TOKEN_CAP, "margin": CONTEXT_MARGIN, "reply_cap": REPLY_TOKEN_CAP,
                         "max_context_total": max(r["gold"]["tokens"]["context_total"] for r in rows),
                         "max_generated_reply": max(r["gold"]["tokens"]["generated_reply"] for r in rows)},
        "style_token": STYLE_TOKEN,
        "held_out_template_ids": held_out,
        "build_info": info,
        "file_sha256": file_hashes,
        "reference_md5_at_build": {f: hashlib.md5((REPOSITORY_ROOT / f).read_bytes()).hexdigest() for f in reference_files},
        "generator_md5": {f: hashlib.md5((REPOSITORY_ROOT / f).read_bytes()).hexdigest() for f in generator_files},
        "policy_for_training_generator": [
            "Never use the wording of a held_out_template_id (reserved_templates.json lists them).",
            "Reject any generated row whose first user turn hash, or whole-conversation hash for multi-turn rows (tools.build_stage3_tool_testset.conversation_hash), is in locked_prompt_hashes.txt.",
            "Reject any generated row whose tool call (spaces removed, length >= 7) hash is in locked_call_hashes.txt.",
            "Do not edit test_v4.jsonl. A changed set is a new version (test_v5) with a new manifest.",
        ],
        "provisional": [
            "Reply texts for refuse, ask, chat and check rows are placeholders. Scoring uses behavior, reason, slot and checks.",
            "Refusal format is open (owner: placeholder for now): scope doc 2d (oos token plus reason token) vs 10.1 (no new tokens).",
            "Owner decision 2026-11-17: factual questions are answered (fact_question category, gold answers). Time-sensitive facts (current office holders) are refused as LIVE.",
            "check_work rows need the line checker, which is not built. They test the checker, not model generation.",
        ],
        "deferred": ["C1 show steps", "C1 practice", "C2 calculator state", "C3 function analysis", "C5 teach formulas", "C6 mini language",
                     "unit conversion (covered by the existing selection rows)"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows, info = build()
    print(f"rows: {len(rows)}   dropped: {info['dropped']}")
    print(f"existing data hashed: {info['existing_rows_hashed']} rows, {info['existing_unique_prompt_hashes']} unique prompt hashes")
    for category, count in sorted(Counter(r["category"] for r in rows).items()):
        print(f"  {category:20s} {count}")
    if args.dry_run:
        return 0
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    test_path = OUTPUT_DIRECTORY / f"{VERSION}.jsonl"
    test_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    prompts, calls = locked_hashes(rows)
    (OUTPUT_DIRECTORY / "locked_prompt_hashes.txt").write_text("\n".join(prompts) + "\n")
    (OUTPUT_DIRECTORY / "locked_call_hashes.txt").write_text("\n".join(calls) + "\n")
    held_out = sorted({(t.id, t.category, t.subcategory) for t in REGISTRY if t.held_out})
    (OUTPUT_DIRECTORY / "reserved_templates.json").write_text(json.dumps(
        [{"template_id": i, "category": c, "subcategory": s} for i, c, s in held_out], indent=2) + "\n")
    hashes = {name: sha256_file(OUTPUT_DIRECTORY / name) for name in
              (f"{VERSION}.jsonl", "locked_prompt_hashes.txt", "locked_call_hashes.txt", "reserved_templates.json")}
    manifest = manifest_for(rows, info, hashes)
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUTPUT_DIRECTORY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
