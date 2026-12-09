"""O75 bucket weight calculator: beta and per-bucket weights for a KL budget from uniform [host].

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.bucket_weights \
        --errors 0,0,0,0,1,0,3,0 [--kl-budget-nats 0.6931471805599453]

Baseline p is uniform over the buckets; candidate q is the softmax tilt exp(beta * errors). Weights w = q / p have arithmetic
mean 1.0 under the uniform baseline, which is also the frequency-weighted mean under p. No model or checkpoint is touched.
"""

from __future__ import annotations

import argparse
import math

from train.e040_weights import bucket_weights_for_kl_budget


def parse_error_counts(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip() != ""]


def render_bucket_weight_report(error_counts: list[float], kl_budget_nats: float) -> str:
    result = bucket_weights_for_kl_budget(error_counts, kl_budget_nats)
    lines = [
        "Bucket weights [host]",
        f"kl_budget_nats  = {result['kl_budget_nats']:.6f}",
        f"achieved_kl_nats = {result['achieved_kl_nats']:.6f}",
        f"beta            = {result['beta']:.6f}",
        f"weight_mean     = {result['weight_mean']:.6f}",
        f"{'bucket':>6}  {'errors':>8}  {'weight':>8}",
    ]
    for index, (errors, weight) in enumerate(zip(error_counts, result["weights"])):
        lines.append(f"{index:>6}  {errors:>8.3f}  {weight:>8.4f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bucket softmax weights for a KL budget [host].")
    parser.add_argument("--errors", required=True, help="comma-separated non-negative error counts per bucket")
    parser.add_argument("--kl-budget-nats", type=float, default=math.log(2), help="KL(q || uniform) budget in nats")
    arguments = parser.parse_args()
    print(render_bucket_weight_report(parse_error_counts(arguments.errors), arguments.kl_budget_nats))


if __name__ == "__main__":
    main()
