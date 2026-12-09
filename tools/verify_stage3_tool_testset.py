#!/usr/bin/env python3
"""Verify the locked Stage 3 tool test set. Exit status 0 only when nothing is wrong.

    python -m tools.verify_stage3_tool_testset [--extra-data DIR ...]

Hard checks (any failure is an error): file hashes match the manifest, schema, every tool call re-run against the
reference tools and compared with the independent oracle, refusal probes really are unsupported, planted check-my-work
errors, rebuilt hash lists, token budgets, no overlap with existing data (plus any --extra-data directories of
*.jsonl rows), held-out templates match the manifest. The final section is information only: how the current
reference typed-math detector does on these rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage3_chat_runtime import CONTEXT_TOKEN_CAP, REPLY_TOKEN_CAP
from reference.stage3_tool_constraint import allowed_numbers_for_context, span_text_is_accepted
from reference.stage3_tools import canonical_call, detect_typed_math, run_tool_span, split_tool_span, typed_call
from tools import build_stage3_tool_testset as builder
from tools.ffn_observatory.research.probe_split import all_user_turn_hashes
from tools.stage3_testset_oracle import check_oracle, first_wrong_line

BEHAVIORS = {"tool", "typed", "mixed", "followup", "refuse", "tool_refuse", "ask", "chat", "check"}
TIERS = {"in_distribution", "held_out_phrasing"}
ALLOWED_NON_ASCII = {"×"}
MINIMUM_ROWS_PER_CATEGORY = 7


def load_rows(directory: Path) -> list[dict]:
    path = directory / f"{builder.VERSION}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extra_hashes(directories: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for directory in directories:
        for path in sorted(directory.rglob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        hashes.update(all_user_turn_hashes(json.loads(line)))
                    except (ValueError, KeyError, TypeError):
                        continue
    return hashes


def verify(directory: Path = builder.OUTPUT_DIRECTORY, extra_data: list[Path] | None = None) -> tuple[list[str], dict]:
    errors: list[str] = []
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = load_rows(directory)

    for name, expected in manifest["file_sha256"].items():
        if builder.sha256_file(directory / name) != expected:
            errors.append(f"{name}: sha256 differs from the manifest (the locked set was edited)")
    if manifest["rows"] != len(rows):
        errors.append(f"manifest says {manifest['rows']} rows, file has {len(rows)}")

    ids = Counter(r["id"] for r in rows)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    keys: Counter = Counter()
    tokenizer = builder.load_tokenizer()
    held_out_ids = set(manifest["held_out_template_ids"])

    for row in rows:
        rid = row["id"]
        turns, gold = row["turns"], row["gold"]
        if row.get("split") != builder.VERSION or row.get("tier") not in TIERS or gold.get("behavior") not in BEHAVIORS:
            errors.append(f"{rid}: bad split, tier or behavior")
            continue
        if (row["tier"] == "held_out_phrasing") != (row["template_id"] in held_out_ids):
            errors.append(f"{rid}: tier disagrees with the held-out template list")
        roles = [t["role"] for t in turns]
        if roles != ["user", "bot"] * (len(turns) // 2) or len(turns) % 2:
            errors.append(f"{rid}: turns must alternate user, bot and end with bot")
            continue
        keys["\n".join(t["text"].lower().rstrip("?.! ") for t in turns if t["role"] == "user")] += 1
        for turn in turns:
            if any(ord(c) > 127 and c not in ALLOWED_NON_ASCII for c in turn["text"]):
                errors.append(f"{rid}: unexpected non-ASCII character")
        bot = turns[-1]["text"]
        behavior = gold["behavior"]
        history = [(turns[i]["text"], turns[i + 1]["text"]) for i in range(0, len(turns) - 2, 2)]
        context = "\n".join([t["text"] for t in turns[:-1]])
        call = gold["calls"][0]["code"] if gold.get("calls") else None
        previous = builder.previous_result(history)
        if call is not None and canonical_call(call) != call:
            errors.append(f"{rid}: call {call!r} is not in canonical form {canonical_call(call)!r}")
        if call is not None and not span_text_is_accepted(call, allowed_numbers_for_context(context), ans_available="<calc>" in context):
            errors.append(f"{rid}: the decode constraint would not let the model write {call!r}")
        if behavior in ("tool", "typed", "mixed", "followup"):
            result = run_tool_span(call, previous)
            if result.code != "OK":
                errors.append(f"{rid}: {call!r} gives {result.code}")
                continue
            if result.injected_text != gold["result_text"] or result.approx != gold["result_approx"]:
                errors.append(f"{rid}: reference result {result.injected_text!r} differs from stored {gold['result_text']!r}")
            problem = check_oracle(gold["oracle"], result.injected_text, result.approx)
            if problem:
                errors.append(f"{rid}: {problem}")
            if f"<calc>{call}</calc>{gold['result_text']}" not in bot:
                errors.append(f"{rid}: gold bot text does not contain the call and its result")
            if gold["calls"][0]["tool"] != split_tool_span(call)[0]:
                errors.append(f"{rid}: tool name does not match the call")
            for value in gold.get("final_values", []):
                if value not in bot:
                    errors.append(f"{rid}: final value {value!r} not in the gold reply")
            for value in gold.get("forbidden_final", []):
                tail = bot.split("</calc>", 1)[1][len(gold["result_text"]):]
                if value in tail:
                    errors.append(f"{rid}: forbidden value {value!r} appears in the gold reply tail")
            for distractor in gold.get("distractors", []):
                import re
                if distractor in re.findall(r"\d+", call + " " + gold["result_text"]):
                    errors.append(f"{rid}: distractor {distractor} appears in the call or result")
        elif behavior == "tool_refuse":
            result = run_tool_span(call, previous)
            if result.code == "OK":
                errors.append(f"{rid}: {call!r} succeeds, so it is not a refusal")
            elif result.injected_text != gold["result_text"] or result.code != gold["result_code"] or result.tag != gold["result_tag"]:
                errors.append(f"{rid}: reference gives {result.injected_text!r} ({result.code}), stored {gold['result_text']!r}")
            if not bot.startswith(f"<calc>{call}</calc>{gold['result_text']} "):
                errors.append(f"{rid}: reply does not start with the call and its result tag")
            if gold["reason"] not in ("NOTOOL", "LIVE", "OPINION", "LONGTEXT"):
                errors.append(f"{rid}: unknown reason {gold['reason']}")
        elif behavior == "refuse":
            if not gold.get("must_not_call_tool") or "<calc>" in bot:
                errors.append(f"{rid}: refusal must not call a tool")
            if gold.get("probe_call") and run_tool_span(gold["probe_call"]).code == "OK":
                errors.append(f"{rid}: the reference tools answer {gold['probe_call']!r}, so it is not out of scope")
            if gold["reason"] not in ("NOTOOL", "LIVE", "OPINION", "LONGTEXT"):
                errors.append(f"{rid}: unknown reason {gold['reason']}")
        elif behavior in ("ask", "chat"):
            if not gold.get("must_not_call_tool") or "<calc>" in bot:
                errors.append(f"{rid}: {behavior} row must not call a tool")
            if gold.get("answer_required") and not any(rx in bot.lower() for rx in gold["reply_regex_any"]):
                errors.append(f"{rid}: gold fact reply does not contain its answer")
        elif behavior == "check" and first_wrong_line(gold["check_family"], gold["lines"]) != gold["first_wrong_line"]:
            errors.append(f"{rid}: planted error does not match the lines")
        total, generated, unknown = builder.token_budget(tokenizer, turns, gold)
        if (total, generated, unknown) != (gold["tokens"]["context_total"], gold["tokens"]["generated_reply"], gold["tokens"]["unknown_tokens"]):
            errors.append(f"{rid}: stored token counts are stale")
        if total > CONTEXT_TOKEN_CAP - builder.CONTEXT_MARGIN or generated > REPLY_TOKEN_CAP:
            errors.append(f"{rid}: over the token budget ({total} context, {generated} reply)")
        if unknown and gold["path"] != "front_end":
            errors.append(f"{rid}: unknown tokens on a model row")

    errors += [f"duplicate conversation: {k!r}" for k, n in keys.items() if n > 1]

    prompts, calls = builder.locked_hashes(rows)
    for name, expected in (("locked_prompt_hashes.txt", prompts), ("locked_call_hashes.txt", calls)):
        stored = (directory / name).read_text().split()
        if stored != expected:
            errors.append(f"{name} does not match the rows")

    existing, _ = builder.existing_hashes()
    existing |= extra_hashes(extra_data or [])
    locked = set(prompts)
    overlap = locked & existing
    if overlap:
        errors.append(f"{len(overlap)} locked prompt hash(es) also appear in existing or extra training/eval data")

    per_category = Counter(r["category"] for r in rows)
    errors += [f"category {c} has only {n} rows" for c, n in per_category.items() if n < MINIMUM_ROWS_PER_CATEGORY]

    # information only: the current reference typed-math detector
    typed = [r for r in rows if r["gold"]["behavior"] == "typed"]
    misses: dict[str, int] = defaultdict(int)
    wrong_tool: dict[str, int] = defaultdict(int)
    for r in typed:
        found = detect_typed_math(r["turns"][-2]["text"])
        want = r["gold"]["calls"][0]["code"]
        if found is None:
            misses[r["template_id"]] += 1
        elif typed_call(found) != want:
            wrong_tool[r["template_id"]] += 1
    grabbed = [r["id"] for r in rows if r["gold"]["behavior"] not in ("typed", "refuse", "tool_refuse") and detect_typed_math(r["turns"][-2]["text"]) is not None]
    refusal_grabbed = [r["id"] for r in rows if r["gold"]["behavior"] in ("refuse", "tool_refuse") and detect_typed_math(r["turns"][-2]["text"]) is not None]
    report = {
        "rows": len(rows),
        "typed_rows": len(typed),
        "detector_recognized": len(typed) - sum(misses.values()) - sum(wrong_tool.values()),
        "detector_missed_by_template": dict(sorted(misses.items())),
        "detector_wrong_tool_by_template": dict(sorted(wrong_tool.items())),
        "non_typed_rows_grabbed_by_detector": grabbed,
        "refusal_rows_routed_to_a_tool_by_detector": refusal_grabbed,
    }
    return errors, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-data", action="append", default=[], type=Path)
    args = parser.parse_args()
    errors, report = verify(extra_data=args.extra_data)
    print(json.dumps(report, indent=2))
    if errors:
        print(f"\n{len(errors)} ERROR(S)")
        for message in errors[:60]:
            print("  " + message)
        return 1
    print("\nOK: locked set verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
