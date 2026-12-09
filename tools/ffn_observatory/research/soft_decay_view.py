"""R85 configured-versus-realized soft-decay schedule viewer [host].

Input is an explicit JSON schedule. Each round has ``round_id``, ``configured_weights``
(bucket -> finite non-negative weight), ``mastered_buckets``, ``sampling_floor``,
``weight_change_reasons`` (bucket -> non-empty explanation), and optional ``realized``.
The optional realized object has ``bucket_counts`` and optional ``bucket_probabilities``.
When counts are absent the realized values remain null; configured weights are never
used as a substitute. No training data, model, or checkpoint is read.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from collections.abc import Mapping
from pathlib import Path


def _finite_nonnegative(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return result


def _normalise(values: Mapping[str, float], label: str) -> dict[str, float]:
    total = sum(values.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{label} must have a positive finite sum")
    return {key: value / total for key, value in values.items()}


def build_soft_decay_schedule(document: Mapping[str, object]) -> dict:
    """Validate schedule records and derive normalized and observed bucket rates."""
    rounds = document.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("rounds must be a non-empty list")
    output: list[dict] = []
    seen_rounds: set[str] = set()
    for index, raw in enumerate(rounds):
        label = f"rounds[{index}]"
        if not isinstance(raw, Mapping):
            raise TypeError(f"{label} must be an object")
        round_id = raw.get("round_id")
        if not isinstance(round_id, str) or not round_id.strip() or round_id in seen_rounds:
            raise ValueError(f"{label}.round_id must be non-empty and unique")
        seen_rounds.add(round_id)
        configured_raw = raw.get("configured_weights")
        if not isinstance(configured_raw, Mapping) or not configured_raw:
            raise ValueError(f"{label}.configured_weights must be a non-empty object")
        configured = {
            str(bucket): _finite_nonnegative(weight, f"{label}.configured_weights[{bucket!r}]")
            for bucket, weight in configured_raw.items()
        }
        if any(not bucket for bucket in configured):
            raise ValueError(f"{label}.configured_weights bucket names must be non-empty")
        configured_probabilities = _normalise(configured, f"{label}.configured_weights")
        floor = _finite_nonnegative(raw.get("sampling_floor"), f"{label}.sampling_floor")
        if floor <= 0 or floor > 1:
            raise ValueError(f"{label}.sampling_floor must be in (0, 1]")
        mastered = raw.get("mastered_buckets")
        if not isinstance(mastered, list) or any(not isinstance(bucket, str) for bucket in mastered):
            raise ValueError(f"{label}.mastered_buckets must be a list of bucket names")
        if len(set(mastered)) != len(mastered) or not set(mastered) <= set(configured):
            raise ValueError(f"{label}.mastered_buckets must be unique configured bucket names")
        reasons_raw = raw.get("weight_change_reasons")
        if not isinstance(reasons_raw, Mapping):
            raise TypeError(f"{label}.weight_change_reasons must be an object")
        reasons: dict[str, str] = {}
        for bucket, reason in reasons_raw.items():
            if bucket not in configured or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{label}.weight_change_reasons needs a non-empty reason for configured buckets")
            reasons[bucket] = reason.strip()
        if index > 0:
            prior = output[-1]["configured_weights"]
            for bucket, weight in configured.items():
                if bucket in prior and weight != prior[bucket] and bucket not in reasons:
                    raise ValueError(f"{label} changed {bucket!r} weight without a reason")

        realized_raw = raw.get("realized")
        realized_weights: dict[str, float] | None = None
        realized_probabilities: dict[str, float] | None = None
        counts: dict[str, int] | None = None
        if realized_raw is not None:
            if not isinstance(realized_raw, Mapping):
                raise ValueError(f"{label}.realized must be an object or null")
            counts_raw = realized_raw.get("bucket_counts")
            if not isinstance(counts_raw, Mapping):
                raise ValueError(f"{label}.realized.bucket_counts must be an object when realized data is supplied")
            counts = {}
            for bucket, count in counts_raw.items():
                if bucket not in configured or not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise ValueError(f"{label}.realized.bucket_counts[{bucket!r}] must be a non-negative integer for a configured bucket")
                counts[bucket] = count
            total = sum(counts.values())
            if total > 0:
                realized_probabilities = {bucket: count / total for bucket, count in counts.items()}
                baseline = _normalise(configured, f"{label}.configured_weights")
                realized_weights = {bucket: probability / baseline[bucket] for bucket, probability in realized_probabilities.items()}
            supplied_probabilities = realized_raw.get("bucket_probabilities")
            if supplied_probabilities is not None:
                if not isinstance(supplied_probabilities, Mapping):
                    raise ValueError(f"{label}.realized.bucket_probabilities must be an object")
                supplied = {bucket: _finite_nonnegative(probability, f"{label}.realized.bucket_probabilities[{bucket!r}]")
                            for bucket, probability in supplied_probabilities.items()}
                if set(supplied) - set(configured) or (supplied and not math.isclose(sum(supplied.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)):
                    raise ValueError(f"{label}.realized.bucket_probabilities must normalize over configured buckets")
                if realized_probabilities is not None and any(not math.isclose(supplied.get(bucket, 0.0), value, rel_tol=1e-9, abs_tol=1e-9)
                                                               for bucket, value in realized_probabilities.items()):
                    raise ValueError(f"{label}.realized probabilities disagree with the recorded bucket counts")
                realized_probabilities = dict(supplied)
        for bucket in mastered:
            if configured[bucket] <= 0 or configured_probabilities[bucket] + 1e-12 < floor:
                raise ValueError(f"{label}: mastered bucket {bucket!r} is below the configured sampling floor")
        output.append({"round_id": round_id, "configured_weights": configured,
                       "configured_probabilities": configured_probabilities, "mastered_buckets": mastered,
                       "sampling_floor": floor, "weight_change_reasons": reasons,
                       "realized_counts": counts, "realized_probabilities": realized_probabilities,
                       "realized_weights": realized_weights})
    bucket_names = sorted({bucket for row in output for bucket in row["configured_weights"]})
    return {"result_label": "[host]", "buckets": bucket_names, "rounds": output}


def render_schedule_html(schedule: Mapping[str, object]) -> str:
    """Render a dependency-free SVG schedule chart and an accessible data table."""
    rounds = schedule["rounds"]
    buckets = schedule["buckets"]
    assert isinstance(rounds, list) and isinstance(buckets, list)
    width, height, margin = 900, 430, 70
    plot_w, plot_h = width - margin * 2, height - margin * 2
    max_value = max([1.0] + [float(value) for row in rounds for value in row["configured_probabilities"].values()])
    colors = ("#286f8e", "#d47a28", "#4e8b57", "#9a5b88", "#6875a5", "#aa9a39")
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Configured and realized bucket probabilities by round">',
             f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333"/>',
             f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333"/>']
    step = plot_w / max(1, len(rounds))
    for round_index, row in enumerate(rounds):
        x_center = margin + step * (round_index + 0.5)
        parts.append(f'<text x="{x_center}" y="{height-margin+25}" text-anchor="middle">{html.escape(row["round_id"])}</text>')
        for bucket_index, bucket in enumerate(buckets):
            configured_probability = row["configured_probabilities"].get(bucket)
            if configured_probability is None:
                continue
            color = colors[bucket_index % len(colors)]
            x = x_center - 16 + bucket_index * 7
            bar_h = plot_h * configured_probability / max_value
            y = height - margin - bar_h
            reason = row["weight_change_reasons"].get(bucket, "No configured weight change recorded")
            tip = html.escape(f'{bucket}: configured probability {configured_probability:.6g}; {reason}')
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="5" height="{bar_h:.1f}" fill="{color}"><title>{tip}</title></rect>')
            realized = row["realized_probabilities"]
            if realized is not None and bucket in realized:
                rh = plot_h * realized[bucket] / max_value
                ry = height - margin - rh
                parts.append(f'<circle cx="{x+2.5:.1f}" cy="{ry:.1f}" r="3" fill="white" stroke="{color}" stroke-width="2"><title>{html.escape(bucket)}: realized frequency {realized[bucket]:.6g}</title></circle>')
    parts.append('</svg>')
    legend = " ".join(f'<span style="color:{colors[i % len(colors)]}">■ {html.escape(bucket)}</span>' for i, bucket in enumerate(buckets))
    table_rows = []
    for row in rounds:
        for bucket in buckets:
            configured = row["configured_weights"].get(bucket)
            if configured is None:
                continue
            realized = row["realized_probabilities"]
            actual = "null" if realized is None or bucket not in realized else f'{realized[bucket]:.6g}'
            reason = html.escape(row["weight_change_reasons"].get(bucket, "—"))
            table_rows.append(f'<tr><td>{html.escape(row["round_id"])}</td><td>{html.escape(bucket)}</td><td>{configured:.6g}</td><td>{row["configured_probabilities"][bucket]:.6g}</td><td>{actual}</td><td>{row["sampling_floor"]:.6g}</td><td>{reason}</td></tr>')
    return ('<!doctype html><meta charset="utf-8"><title>Soft-decay schedule [host]</title>'
            '<style>body{font:15px system-ui;max-width:1100px;margin:2rem auto;color:#202a33}svg{width:100%;border:1px solid #ddd}table{border-collapse:collapse;width:100%}th,td{padding:.45rem;border:1px solid #ccd;text-align:left}thead{background:#edf2f5}</style>'
            '<h1>Soft-decay schedule [host]</h1><p>Bars show configured normalized probability. White circles show realized frequency when present; a missing realized value is null.</p>'
            f'<div>{legend}</div>{"".join(parts)}<table><thead><tr><th>Round</th><th>Bucket</th><th>Configured weight</th><th>Configured probability</th><th>Realized frequency</th><th>Floor</th><th>Reason for change</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table>')


def main() -> None:
    parser = argparse.ArgumentParser(description="View configured and realized bucket weights by round [host].")
    parser.add_argument("--input", type=Path, required=True, help="JSON schedule input")
    parser.add_argument("--output", type=Path, required=True, help="HTML chart output")
    args = parser.parse_args()
    document = json.loads(args.input.read_text(encoding="utf-8"))
    schedule = build_soft_decay_schedule(document)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_schedule_html(schedule), encoding="utf-8")
    print(f"Wrote {args.output} [host]")


if __name__ == "__main__":
    main()
