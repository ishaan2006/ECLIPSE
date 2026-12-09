"""Where one Stage 3 token's time goes: a table of stages, what each costs, and where the number comes from.

    python -m tools.stage3_timing_report [--measurements golden/stage3_timing/measurements.json] [--write docs/STAGE3_TIMING_TABLE.md]

Every row says how its number was obtained:
  derived     MAC count x the K1 measured ticks per MAC (K1 timed the real exported layers in CEmu)
  measured    a CEmu microbenchmark result in measurements.json
  assumed     carried over from the older estimator, never measured
  UNMEASURED  no number exists; the row names the benchmark that would produce it, and it is left out of every total

Totals are therefore a lower bound on the real cost. Units are Timer 2 32 kHz ticks from CEmu, not calculator time.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

TICKS_PER_SECOND = 32768.0
DEFAULT_MEASUREMENTS = Path(__file__).resolve().parents[1] / "golden/stage3_timing/measurements.json"

WIDTH, KV_DIM, EXPERT_HIDDEN, TOP_K, EXPERTS, WINDOW, LAYERS, ATTENTION_LAYERS = 256, 64, 256, 32, 4, 64, 6, 1
RECURRENT = LAYERS - ATTENTION_LAYERS
MLP_MACS = WIDTH * EXPERTS + WIDTH * EXPERT_HIDDEN + TOP_K * WIDTH


@dataclass
class Stage:
    name: str
    kind: str  # derived | measured | assumed | unmeasured
    macs: int = 0
    measurement: str = ""
    fixed_ticks: float = 0.0
    bench: str = ""  # for unmeasured rows: the benchmark that would give the number
    key: str = ""  # measurements.json key that fills an unmeasured row once it exists


STAGES = [
    Stage("minGRU gate + candidate matmuls (5 layers)", "measured", measurement="mingru_matmul_5l", macs=RECURRENT * 2 * WIDTH * WIDTH),
    Stage("Expert router + up + down matmuls (6 layers)", "measured", measurement="moe_expert_6l", macs=LAYERS * MLP_MACS),
    Stage("Attention Q/K/V/O projections (1 layer)", "derived", macs=4 * WIDTH * KV_DIM),
    Stage("Attention scores + weighted sum, 64-token window (1 layer)", "derived", macs=2 * WINDOW * KV_DIM),
    Stage("Output head, class-factored (64 rows)", "derived", macs=64 * WIDTH),
    Stage("Top-32 selection (6 layers)", "measured", measurement="k6_top32"),
    Stage("Requantization divisions", "measured", measurement="k5_divisions"),
    Stage("Lookups, histograms, misc per layer (old 180 ticks x 6)", "assumed", fixed_ticks=LAYERS * 180.0),
    Stage("Embedding lookup", "unmeasured", bench="embedding read from flash, one token", key="embedding"),
    Stage("minGRU elementwise: sigmoid/tanh tables, state update (5 layers)", "unmeasured", bench="recurrent elementwise pass at width 256", key="mingru_elementwise"),
    Stage("Attention softmax + KV append (1 layer)", "unmeasured", bench="softmax over 64 scores plus KV write", key="attention_softmax"),
    Stage("Copy operator (pointer logits over the prompt)", "unmeasured", bench="copy operator over 128 positions", key="copy_operator"),
    Stage("Decode grammar mask (allowed tokens)", "unmeasured", bench="ToolSpanConstraint on device, per token", key="constraint_mask"),
    Stage("Argmax / sampling over 1024 logits", "unmeasured", bench="argmax over class + token logits", key="argmax"),
    Stage("Flash weight streaming stalls", "unmeasured", bench="whole-model run with weights in the archive vs a RAM copy", key="flash_stalls"),
]

# Per-reply stages (not per token)
REPLY_STAGES = [
    ("Tool call execution (calc / solve / expand / factor / integrate / convert / evaluate)", "tool_run", "reference tool math ported to C, one call"),
    ("Result injection tokenization", "injection_tokenize", "digits to tokens for the injected result"),
    ("Prompt tokenization", "prompt_tokenize", "integer BPE encode of a 40-character prompt"),
    ("Detokenize + draw reply", "detokenize", "tokens to characters on screen"),
]

# (label, prompt tokens, generated tokens, tool calls, injected tokens per call)
SCENARIOS = [
    ("short chat reply", 6, 12, 0, 0),
    ("arithmetic with one tool call", 14, 14, 1, 4),
    ("word problem with one tool call", 30, 20, 1, 5),
    ("longest reply (45 tokens, 128-token context)", 60, 45, 0, 0),
]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ticks_per_mac(measurements: dict) -> float:
    k1 = measurements["k1_dense"]
    return float(k1["ticks"]) / float(k1["macs"])


def uses_k1_rate(stage: Stage, measurements: dict) -> bool:
    """Older measurement files can price projection groups from their MAC count."""
    return stage.kind == "derived" or (stage.kind == "measured" and stage.macs > 0 and stage.measurement not in measurements)


def stage_ticks(stage: Stage, measurements: dict) -> float | None:
    if uses_k1_rate(stage, measurements):
        return stage.macs * ticks_per_mac(measurements)
    if stage.kind == "measured":
        return float(measurements[stage.measurement]["ticks"])
    if stage.kind == "assumed":
        return stage.fixed_ticks
    entry = measurements.get(stage.key)
    return float(entry["ticks"]) if entry else None


def per_token(measurements: dict) -> list[tuple[Stage, float | None]]:
    return [(stage, stage_ticks(stage, measurements)) for stage in STAGES]


def known_total(rows) -> float:
    return sum(ticks for _, ticks in rows if ticks is not None)


def reply_ticks(measurements: dict, token_ticks: float, prompt: int, generated: int, calls: int, injected: int) -> tuple[float, list[str]]:
    """Lower bound for one reply, in ticks, and the names of the per-reply stages that are missing from it."""
    total = (prompt + generated + calls * injected) * token_ticks
    missing = []
    for label, key, _ in REPLY_STAGES:
        needed = (key == "tool_run" and calls) or (key == "injection_tokenize" and calls) or key in ("prompt_tokenize", "detokenize")
        if not needed:
            continue
        entry = measurements.get(key)
        if entry:
            total += float(entry["ticks"]) * (calls if key in ("tool_run", "injection_tokenize") else 1)
        else:
            missing.append(label)
    return total, missing


def seconds(ticks: float) -> str:
    return f"{ticks / TICKS_PER_SECOND:.3f} s"


def render(measurements: dict) -> str:
    rows = per_token(measurements)
    total = known_total(rows)
    lines = ["# Stage 3 timing table", "",
             ("Timer 2 32 kHz ticks from headless CEmu (OS 5.8.2 ROM), not calculator time. Generated by `tools/stage3_timing_report.py` from "
             "`golden/stage3_timing/measurements.json`. Rows marked UNMEASURED have no number and are left out of every total, so totals are lower bounds."), "",
             f"K1 rate: {ticks_per_mac(measurements):.5f} ticks per MAC ({measurements['k1_dense']['ticks']} ticks for {measurements['k1_dense']['macs']:,} MACs).", "",
             "## One generated token", "",
             "| Stage | Ticks | Share of known | How the number was obtained |", "| --- | ---: | ---: | --- |"]
    for stage, ticks in rows:
        if ticks is None:
            lines.append(f"| {stage.name} | ? | ? | UNMEASURED: {stage.bench} |")
            continue
        if uses_k1_rate(stage, measurements):
            how = f"derived: {stage.macs:,} MACs x K1 rate"
        elif stage.kind == "measured":
            how = f"measured: {measurements[stage.measurement].get('note', stage.measurement)}"
        elif stage.kind == "assumed":
            how = "assumed, from the older estimator"
        else:
            how = "measured (measurements.json)"
        lines.append(f"| {stage.name} | {ticks:,.0f} | {100 * ticks / total:.1f}% | {how} |")
    unmeasured = [s for s, t in rows if t is None]
    lines += ["", f"**Known total: {total:,.0f} ticks = {seconds(total)} per token** (lower bound; {len(unmeasured)} stages unmeasured).", "",
              "## Whole replies (lower bounds)", "",
              "A reply costs one full forward pass for every prompt token, every generated token, and every injected result token.", "",
              "| Scenario | Prompt | Generated | Injected | Passes | Known time | Missing from this number |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for label, prompt, generated, calls, injected in SCENARIOS:
        ticks, missing = reply_ticks(measurements, total, prompt, generated, calls, injected)
        passes = prompt + generated + calls * injected
        lines.append(f"| {label} | {prompt} | {generated} | {calls * injected} | {passes} | {seconds(ticks)} | {'; '.join(missing) or 'none'} |")
    lines += ["", "## Benchmarks still to write (each fills one UNMEASURED row)", ""]
    lines += [f"- {s.name}: {s.bench} (`{s.key}`)" for s in unmeasured]
    lines += [f"- {label}: {bench} (`{key}`)" for label, key, bench in REPLY_STAGES if key not in measurements]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--write", type=Path, default=None)
    args = parser.parse_args()
    text = render(load(args.measurements))
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
