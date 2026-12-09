"""Build E028 operation-time and derived-share rows from one raw CEmu result block."""
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
RAW = EXPERIMENT / "raw/profile_run.json"
RESULTS = EXPERIMENT / "results.csv"
LABEL = "CEmu-standin-rom"
HEADER = ["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
          "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"]


def main() -> None:
    raw = json.loads(RAW.read_text())
    if raw["run_status"] != "COMPLETE":
        raise ValueError(f"CEmu run did not complete: {raw['run_status']}")
    entries = raw["entries"]
    if entries["hash_mism"] != 0 or entries["token_mism"] != 0:
        raise ValueError("profile program failed the position-0 golden check")
    commit = "e886d3a"
    now = datetime.now(UTC).isoformat(timespec="seconds")
    metric_categories = {
        "embedding": "emb",
        "rmsnorm": "rms",
        "requantization": "req",
        "int8_dot_product": "i8dot",
        "ternary_kernel": "t3kern",
        "attention": "attn",
        "mlp_linear_group": "mlp",
        "attention_projection_group": "proj",
        "output_head": "head",
        "whole_forward": "total",
    }
    rows = []
    medians = {}
    for metric, short_name in metric_categories.items():
        median = entries[f"{short_name}_med"]
        medians[metric] = median
        rows.append(["E028", "S2MIX_position0", f"{metric}_time", "timer_32k_ticks", median, LABEL, 31,
                     median, entries[f"{short_name}_min"], entries[f"{short_name}_max"], entries[f"{short_name}_iqr"],
                     commit, now])

    # Exclusive phase shares are ratios of each phase's measured median to the full-forward median.
    # MLP and projection group rows are a second view of the linear-work partition and overlap the detailed rows.
    exclusive = ["embedding", "rmsnorm", "requantization", "int8_dot_product", "ternary_kernel", "attention", "output_head"]
    accounted_ticks = sum(medians[name] for name in exclusive)
    other_ticks = medians["whole_forward"] - accounted_ticks
    if other_ticks < 0:
        raise ValueError(f"operation totals exceed whole-forward median by {-other_ticks} ticks")
    phase_ticks = {**{name: medians[name] for name in exclusive}, "other_uninstrumented": other_ticks}
    for metric, ticks in phase_ticks.items():
        ratio = 100.0 * ticks / medians["whole_forward"]
        rows.append(["E028", "S2MIX_position0", f"{metric}_share_of_median_forward", "percent_of_median", ratio,
                     f"derived from {LABEL} medians", 1, ratio, ratio, ratio, 0, commit, now])

    linear_ticks = medians["mlp_linear_group"] + medians["attention_projection_group"]
    requant_share_linear = 100.0 * medians["requantization"] / linear_ticks
    rows.append(["E028", "S2MIX_position0", "requantization_share_of_linear_median", "percent_of_median_linear",
                 requant_share_linear, f"derived from {LABEL} medians", 1, requant_share_linear, requant_share_linear,
                 requant_share_linear, 0, commit, now])
    with RESULTS.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(HEADER)
        writer.writerows(rows)

    summary = [
        "# E028 conclusions",
        "",
        "All measurements are `[CEmu-standin-rom]`, using Timer 2 at 32768 Hz. The profile binary passed the position-0 golden check (0 logit-hash mismatches, 0 token mismatches). It collected 31 timed position-0 forwards after one warm-up.",
        "",
        f"The measured median full forward took {medians['whole_forward']:,} 32 kHz ticks ({medians['whole_forward'] / 32768:.3f} seconds). Requantization instrumentation consumed {medians['requantization']:,} ticks, {100 * medians['requantization'] / medians['whole_forward']:.2f}% of the median full forward and {requant_share_linear:.2f}% of the median mixed linear work. The hypothesis that it would consume at least 50% is falsified.",
        "",
        "The largest exclusive phase was the tied output head. Detailed linear sub-phases (requantization, INT8 dot products and ternary kernel) partition linear work. `mlp_linear_group` and `attention_projection_group` are aggregate views of the same linear work and overlap those detail rows; do not sum the aggregate rows with detailed rows.",
        "",
        "The uninstrumented remainder includes RoPE, KV quantization, residual additions, SwiGLU and timer bookkeeping. Category ratios are ratios of measured medians, not medians of per-sample ratios. The operation counters are timer ticks (one tick is 30.5 microseconds); they are not exact 48 MHz CPU cycle counts.",
    ]
    (EXPERIMENT / "conclusions.md").write_text("\n".join(summary) + "\n")
    (EXPERIMENT / "summary.md").write_text("# E028 summary\n\n" + summary[2] + "\n")
    import matplotlib.pyplot as plt

    figure_directory = EXPERIMENT / "figures"
    figure_directory.mkdir(exist_ok=True)
    plot_categories = ["embedding", "rmsnorm", "requantization", "int8_dot_product", "ternary_kernel",
                       "attention", "output_head", "other_uninstrumented"]
    plot_values = [100 * phase_ticks[name] / medians["whole_forward"] for name in plot_categories]
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(plot_categories, plot_values, color="#286a8c")
    axis.set_ylabel("Share of median forward (%)")
    axis.set_title("E028 S2MIX position-0 operation profile [CEmu-standin-rom]")
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    figure.savefig(figure_directory / "profile_shares.png", dpi=150)
    plt.close(figure)
    print(f"wrote {len(rows)} metric rows; median requant share={100 * medians['requantization'] / medians['whole_forward']:.2f}%")


if __name__ == "__main__":
    main()
