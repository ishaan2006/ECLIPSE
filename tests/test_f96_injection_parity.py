from tools.f96_injection_parity import audit_rows, compare_row


class StubProcessor:
    def encode(self, text, out_type=int):
        if text == "162":
            return [929, 985, 992, 983]
        if text == "ERR":
            return [929, 42]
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


def test_f96_hand_checked_matching_and_mismatching_rows():
    processor = StubProcessor()
    matching = compare_row(row("Done."), processor, 0)
    mismatching = compare_row(row("<calc>81+81</calc>162"), processor, 1)

    assert matching["differences"] == []
    assert mismatching["differences"] == [
        {
            "index": 52,
            "status": "only_training",
            "training_index": 52,
            "runtime_index": None,
            "training_token_id": 929,
            "runtime_token_id": None,
        }
    ]
    assert mismatching["training_loss_mask"][52] == 0.0

    summary = audit_rows([row("Done."), row("<calc>81+81</calc>162")], processor)
    assert summary["counts"] == {
        "rows": 2,
        "rows_with_calc": 1,
        "rows_with_any_difference": 1,
        "rows_with_intentional_difference": 1,
        "rows_with_unintentional_difference": 0,
        "rows_with_calc_difference": 1,
        "rows_without_calc": 1,
        "rows_without_calc_difference": 1,
    }
    assert summary["difference_types"] == {"only_training": 1}
    assert summary["token_denominators"]["intentional_differences"] == 1
    assert summary["token_denominators"]["unintentional_differences"] == 0
    assert summary["is_parity_clean"] is True
    assert summary["whitelist_version"] == "r96-injection-whitelist-v1"
