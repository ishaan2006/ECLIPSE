"""Coverage audit for the Stage 3 tool training set.

Builds the list of things the reference tools can do (tools, failure tags, units, equation shapes, functions, follow-up
forms), counts how many training rows show each one, and prints the ones below a minimum. Run after every change to the
generator:

    python -m tools.audit_stage3_tool_train_coverage [--data datasets/stage3_tool_train/train_v1.jsonl] [--minimum 40]

Exit code 1 when a feature has fewer rows than the minimum, so it can gate a build.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.stage3_tool_math import UNSUPPORTED_FUNCTIONS
from reference.stage3_tools import _REASON_TAGS, run_tool_span, split_tool_span
from tools.stage3_testset_oracle import UNIT_KIND

CALC_SPAN = re.compile(r"<calc>([^<]*)</calc>")
ALL_TAGS = sorted({tag for _, tag in _REASON_TAGS} | {"syntax", "input", "other"})
# Tags that cannot be reached from a model-written call, so they are not required.
NOT_REQUIRED_TAGS = {"input", "other", "syntax", "places", "variables"}
CALC_FUNCTIONS = ("sqrt", "gcd", "lcm", "round", "abs", "min", "max", "mod")


def degree_of(argument: str) -> int:
    degree = 1 if re.search(r"[xyz]", argument) else 0
    for match in re.finditer(r"\^(\d+)", argument):
        degree = max(degree, int(match.group(1)))
    return degree


def features_of_row(row: dict) -> set[str]:
    found: set[str] = set()
    previous = None
    texts = [t["text"] for t in row["turns"] if t["role"] == "bot"]
    behavior = row.get("gold", {}).get("behavior")
    if behavior:
        found.add(f"behavior:{behavior}")
    found.add(f"category:{row.get('category')}")
    turns = len([t for t in row["turns"] if t["role"] == "user"])
    if turns >= 2:
        found.add("multi_turn")
    for text in texts:
        for match in CALC_SPAN.finditer(text):
            span = match.group(1)
            tool, argument = split_tool_span(span)
            result = run_tool_span(span, previous)
            used_ans = bool(re.search(r"\bans\b", argument))
            if used_ans:
                found.add(f"ans_in:{tool}")
                if result.code != "OK":
                    found.add("ans_error")
            previous = result
            if result.code != "OK":
                found.add(f"fail:{result.injected_text}")
                found.add(f"fail_tool:{tool}:{result.tag}")
                continue
            found.add(f"ok:{tool}")
            if tool == "calc":
                for name in CALC_FUNCTIONS:
                    if name + "(" in argument:
                        found.add(f"calc_fn:{name}")
                for symbol, label in (("%", "percent"), ("^", "power"), (".", "decimal"), ("/", "division"), ("pi", "pi")):
                    if symbol in argument:
                        found.add(f"calc_op:{label}")
                if "/" in result.injected_text:
                    found.add("calc_result:fraction")
                if result.approx:
                    found.add("calc_result:rounded")
                if argument.count("(") >= 2:
                    found.add("calc_op:nested")
            elif tool == "solve":
                equations = argument.count(";") + 1
                unknowns = len(set(re.findall(r"[xyz]", argument)))
                if equations > 1:
                    found.add(f"solve:system{equations}")
                else:
                    deg = degree_of(argument)
                    found.add(f"solve:degree{deg}")
                    if result.injected_text in ("every x", "no solution", "no real solution", "true", "false"):
                        found.add(f"solve_result:{result.injected_text}")
                    if " or " in result.injected_text:
                        found.add("solve_result:two_roots")
                    if result.approx:
                        found.add("solve_result:rounded_root")
                    if unknowns >= 2:
                        found.add("solve:several_unknowns")
                if result.injected_text.startswith(("infinitely", "no solution")) and equations > 1:
                    found.add(f"solve_result:system_{result.injected_text.split()[0]}")
            elif tool == "factor":
                found.add(f"fac:degree{degree_of(argument)}")
                if re.fullmatch(r"-?\d+", argument.strip()):
                    found.add("fac:integer")
                if "^" in result.injected_text and re.search(r"\)\^\d", result.injected_text):
                    found.add("fac:repeated")
                if re.search(r"[xy]", argument) and result.injected_text.replace(" ", "") == argument.replace(" ", ""):
                    found.add("fac:irreducible")
            elif tool == "expand":
                found.add(f"expand:degree{degree_of(result.injected_text)}")
                if len(set(re.findall(r"[xyz]", argument))) >= 2:
                    found.add("expand:several_vars")
            elif tool == "integrate":
                bounds = argument.count(",")
                found.add(f"int:{'definite' if bounds else 'indefinite'}:degree{degree_of(argument.split(',')[0])}")
                if bounds and "-" in argument.split(",", 1)[1]:
                    found.add("int:negative_bound")
            elif tool == "evaluate":
                found.add(f"at:vars{argument.count('=')}")
            elif tool == "convert":
                parts = argument.split()
                if len(parts) >= 3:
                    source, target = parts[-2], parts[-1]
                    found.add(f"conv_from:{source}")
                    found.add(f"conv_to:{target}")
                    found.add(f"conv_kind:{UNIT_KIND.get(source, '?')}")
                    if "/" in parts[0]:
                        found.add("conv:fraction_value")
                    if "." in parts[0]:
                        found.add("conv:decimal_value")
                    if parts[0].startswith("-"):
                        found.add("conv:negative_value")
    return found


def universe() -> dict[str, str]:
    """Every feature the tools can produce, with the reason it is required."""
    required: dict[str, str] = {}
    for tag in ALL_TAGS:
        if tag in NOT_REQUIRED_TAGS:
            continue
        for kind in ("ERR", "no"):
            # unit, bounds and unknowns cannot be written by the model (the decode grammar allows only known units, numeric
            # bounds and x, y, z), so they are not required
            if (kind, tag) in {("ERR", "root"), ("ERR", "zero"), ("ERR", "range"), ("ERR", "whole"), ("ERR", "units"),
                               ("ERR", "values"), ("ERR", "ans")}:
                required[f"fail:{kind} {tag}"] = "failure text"
        if tag in {"trig", "log", "exponent", "denominator", "radical", "abs", "degree", "irrational", "nonlinear", "equations",
                   "decimal"}:
            required[f"fail:no {tag}"] = "refusal tag"
    for name in sorted(UNSUPPORTED_FUNCTIONS):
        required.setdefault("fail:no trig" if name in ("sin", "cos", "tan", "asin", "acos", "atan") else "fail:no log", "unsupported function")
    for unit, kind in UNIT_KIND.items():
        required[f"conv_from:{unit}"] = f"{kind} unit as source"
        required[f"conv_to:{unit}"] = f"{kind} unit as target"
    for kind in ("length", "mass", "time", "volume", "speed", "temperature"):
        required[f"conv_kind:{kind}"] = "unit kind"
    for name in ("calc_fn:sqrt", "calc_fn:gcd", "calc_fn:lcm", "calc_fn:round", "calc_fn:abs", "calc_op:percent", "calc_op:power",
                 "calc_op:decimal", "calc_op:nested", "calc_op:pi", "calc_result:fraction", "calc_result:rounded"):
        required[name] = "calc form"
    for name in ("solve:degree1", "solve:degree2", "solve:degree3", "solve:degree4", "solve:system2",
                 "solve_result:every x", "solve_result:no solution", "solve_result:no real solution", "solve_result:two_roots",
                 "solve_result:rounded_root", "solve_result:system_infinitely", "solve_result:system_no", "solve_result:true",
                 "solve_result:false"):
        required[name] = "solve form"
    for name in ("fac:degree2", "fac:degree3", "fac:degree4", "fac:integer", "fac:repeated", "fac:irreducible"):
        required[name] = "factor form"
    for name in ("expand:degree1", "expand:degree2", "expand:degree3", "expand:degree4", "expand:several_vars"):
        required[name] = "expand form"
    for degree in range(5):
        required[f"int:indefinite:degree{degree}"] = "integral form"
        required[f"int:definite:degree{degree}"] = "integral form"
    required["int:negative_bound"] = "integral form"
    for count in (1, 2, 3):
        required[f"at:vars{count}"] = "evaluate form"
    for name in ("conv:decimal_value", "conv:negative_value"):
        required[name] = "convert form"
    for tool in ("calc", "solve", "convert", "evaluate", "integrate", "expand", "factor"):
        required[f"ans_in:{tool}"] = "follow-up with ans"
    required["ans_error"] = "ans with no earlier number"
    for tool in ("calc", "solve", "factor", "expand", "integrate", "convert", "evaluate"):
        required[f"ok:{tool}"] = "tool used"
    for behavior in ("typed", "tool", "tool_refuse", "refuse", "ask", "chat", "followup", "mixed"):
        required[f"behavior:{behavior}"] = "behavior"
    required["multi_turn"] = "multi-turn conversation"
    return required


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "datasets/stage3_tool_train/train_v1.jsonl"))
    parser.add_argument("--minimum", type=int, default=40)
    parser.add_argument("--show-all", action="store_true")
    args = parser.parse_args()

    counts: Counter = Counter()
    rows = 0
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows += 1
            counts.update(features_of_row(json.loads(line)))
    required = universe()
    weak = {name: counts.get(name, 0) for name in required if counts.get(name, 0) < args.minimum}
    print(f"rows {rows}; required features {len(required)}; below {args.minimum}: {len(weak)}")
    for name, count in sorted(weak.items(), key=lambda item: (item[1], item[0])):
        print(f"  {count:5d}  {name}   ({required[name]})")
    if args.show_all:
        for name in sorted(required):
            print(f"{counts.get(name, 0):6d}  {name}")
    return 1 if weak else 0


if __name__ == "__main__":
    raise SystemExit(main())
