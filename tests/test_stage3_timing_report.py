import json

from tools import run_stage3_timing_bench as bench
from tools import stage3_timing_report as report

MEASUREMENTS = {
    "k1_dense": {"ticks": 10330, "macs": 360448},
    "k5_divisions": {"ticks": 2442},
    "k6_top32": {"ticks": 363},
}


def test_known_total_matches_the_rebased_estimator():
    from compiler.estimate_kernel_cycles import estimate_stage3_ticks_32k_per_token_rebased

    rows = report.per_token(MEASUREMENTS)
    assert abs(report.known_total(rows) - estimate_stage3_ticks_32k_per_token_rebased()["total"]) < 1e-6


def test_unmeasured_rows_are_left_out_and_listed():
    rows = report.per_token(MEASUREMENTS)
    missing = [stage.key for stage, ticks in rows if ticks is None]
    assert "copy_operator" in missing and "constraint_mask" in missing
    text = report.render(MEASUREMENTS)
    assert "UNMEASURED" in text and "lower bound" in text


def test_measured_stage_fills_in_and_shrinks_the_missing_list():
    with_copy = {**MEASUREMENTS, "copy_operator": {"ticks": 500}}
    total = report.known_total(report.per_token(with_copy))
    assert total == report.known_total(report.per_token(MEASUREMENTS)) + 500
    assert "`copy_operator`" not in report.render(with_copy).split("still to write")[1]


def test_reply_cost_counts_every_pass_and_reports_missing_per_reply_stages():
    ticks, missing = report.reply_ticks(MEASUREMENTS, 1000.0, prompt=10, generated=5, calls=1, injected=3)
    assert ticks == 18_000.0
    assert any("Tool call execution" in item for item in missing)


def test_bench_output_parser_finds_nested_ticks_after_log_lines():
    text = 'boot...\n{"metrics": {"combined_score": 3.5}, "artifacts": {"median_ticks": "10330"}}\n'
    assert bench.parse_output(text, "median_ticks") == 10330
    assert bench.parse_output("no json here", "median_ticks") is None


def test_seeded_measurements_file_is_valid():
    assert json.loads(bench.MEASUREMENTS.read_text())["k1_dense"]["macs"] == 360448
