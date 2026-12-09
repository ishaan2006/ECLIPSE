from experiments.R1prime_run.source.injection_difference_taxonomy import classify


class StubProcessor:
    def encode(self, text, out_type=int):
        if text == "162":
            return [929, 985, 992, 983]
        if text == "ERR":
            return [42, 43, 44]
        return [ord(char) for char in text]


def row(reply):
    return {
        "style": "normal",
        "category": "general",
        "turns": [
            {"role": "user", "text": "Calculate 81+81"},
            {"role": "bot", "text": reply},
        ],
    }


def test_r1prime_taxonomy_attributes_every_difference_to_leading_929():
    summary = classify([row("Done."), row("<calc>81+81</calc>162"), row("<calc>81+81</calc>ERR")], StubProcessor())
    counts = summary["counts"]
    assert counts["rows"] == 3
    assert counts["difference_records"] == 1
    assert counts["status:only_training"] == 1
    assert counts["training_token_is_929:True"] == 1
    assert counts["rows_all_spans_ERR"] == 1
    assert counts["rows_match_after_removing_only_training_929"] == 3
    assert counts["training_token_929_total"] - counts["runtime_token_929_total"] == 1
