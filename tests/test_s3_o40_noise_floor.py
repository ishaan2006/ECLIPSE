from tools.ffn_observatory.research.noise_floor import summarize_noise_floor


def test_o40_uses_133_selection_rows_and_separates_repeat_noise() -> None:
    rows = 133
    runs = {f"seed{i}": [[True] * (60 + i) + [False] * (rows - 60 - i)] * 2 for i in range(3)}
    report = summarize_noise_floor(runs, bootstrap_resamples=50, bootstrap_seed=1)
    assert report["number_of_rows"] == rows
    assert report["within_seed_repeat_variance"] == 0.0
    assert report["between_seed_variance"] > 0.0
