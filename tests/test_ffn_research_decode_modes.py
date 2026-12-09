"""R27 decode-mode axis: three explicit modes, per-token origin ledger, mode-separated metrics.

All fixtures are synthetic: a bigram "model" whose next token is a lookup table, and a character tokenizer that
prepends the standalone leading token 929 to every result string, as the training encoder does. Expected streams are
written by hand from the table, not computed by the implementation. The parity tests compare against the shipped
runtime's generate_chat_reply as an independent oracle.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from reference.stage3_chat_runtime import CALC_CLOSE_ID, CALC_OPEN_ID, END_TOKEN_ID, generate_chat_reply
from tools.ffn_observatory.research import decode_modes as dm
from tools.ffn_observatory.research.decode_modes import (
    DECODE_MODES,
    MODE_NO_INJECTION,
    MODE_SHIPPED_INJECTION,
    MODE_STRIP929,
    DecodeContract,
    decode_row_under_mode,
    decode_rows_under_modes,
    join_outcomes_by_row,
    origin_ledger,
    summarize_by_mode,
    summarize_pooled_across_modes,
    validate_record,
)

VOCABULARY_SIZE = 4096  # larger than any ID the constraint can offer
LEADING_SPACE_ID = 929
CHARACTER_TO_ID = {
    **{str(digit): 100 + digit for digit in range(10)},
    "+": 110,
    "*": 111,
    "-": 112,
    "E": 120,
    "R": 121,
}
ID_TO_CHARACTER = {token_id: character for character, token_id in CHARACTER_TO_ID.items()}

M, P, R = dm.ORIGIN_MODEL_GENERATED, dm.ORIGIN_PROMPT_COPIED, dm.ORIGIN_RUNTIME_INJECTED

# Prompt contains the digit IDs 3, 4 and 2 and ends with the assistant marker token 2.
PROMPT = [103, 104, 102, 2]
# The model's choice depends only on the last context token. 102 and 103 are digit IDs present in the prompt.
NEXT_TOKEN_BY_LAST_TOKEN = {
    2: CALC_OPEN_ID,
    CALC_OPEN_ID: 106,  # "6"
    106: 111,  # "*"
    111: 107,  # "7"
    107: CALC_CLOSE_ID,
    CALC_CLOSE_ID: 103,
    102: 103,
    103: END_TOKEN_ID,
}


class SyntheticTokenizer:
    def encode(self, text: str, out_type: type = int) -> list[int]:
        assert out_type is int
        return [LEADING_SPACE_ID] + [CHARACTER_TO_ID[character] for character in text]

    def decode(self, token_ids) -> str:
        characters = []
        for token_id in token_ids:
            if token_id == LEADING_SPACE_ID:
                characters.append(" ")
            elif token_id in ID_TO_CHARACTER:
                characters.append(ID_TO_CHARACTER[token_id])
            else:
                raise ValueError(f"synthetic tokenizer has no piece for token {token_id}")
        return "".join(characters)


class BigramModel:
    """Integer logits with a single hot entry; records the context length of every call."""

    def __init__(self, next_token_by_last_token: dict[int, int]) -> None:
        self.next_token_by_last_token = next_token_by_last_token
        self.call_context_lengths: list[int] = []

    def forward(self, token_ids) -> np.ndarray:
        self.call_context_lengths.append(len(token_ids))
        logits = np.zeros(VOCABULARY_SIZE, dtype=np.int64)
        logits[self.next_token_by_last_token.get(int(token_ids[-1]), END_TOKEN_ID)] = 10
        return logits


def _contract(**overrides) -> DecodeContract:
    fields = {
        "model_sha256": "model-fixture-sha",
        "tokenizer_sha256": "tokenizer-fixture-sha",
        "calc_constraint_mode": None,
    }
    fields.update(overrides)
    return DecodeContract(**fields)


def _decode(mode: str, gold: str | None = "42", contract: DecodeContract | None = None, prompt=PROMPT) -> dict:
    return decode_row_under_mode(
        model=BigramModel(NEXT_TOKEN_BY_LAST_TOKEN),
        tokenizer=SyntheticTokenizer(),
        row_id="row-6x7",
        prompt_token_ids=prompt,
        gold_result=gold,
        decode_mode=mode,
        contract=contract or _contract(),
    )


# ---------- hand-computed streams and origin ledgers (exact) ----------


def test_no_injection_stream_and_origins_are_hand_computed():
    record = _decode(MODE_NO_INJECTION)
    assert record["generated_token_ids"] == [6, 106, 111, 107, 7, 103, 5]
    assert record["origins"] == [M, M, M, M, M, P, M]
    assert record["injections"] == []
    assert record["first_expression"] == "6*7"
    assert record["first_expression_result"] == "42"
    assert record["expression_correct"] is True
    assert record["model_call_count"] == 7
    assert record["ended"] is True


def test_shipped_injection_keeps_leading_929_and_marks_exact_positions():
    record = _decode(MODE_SHIPPED_INJECTION)
    assert record["generated_token_ids"] == [6, 106, 111, 107, 7, 929, 104, 102, 103, 5]
    assert record["origins"] == [M, M, M, M, M, R, R, R, P, M]
    assert record["injections"] == [
        {
            "generated_start_index": 5,
            "expression": "6*7",
            "result_text": "42",
            "token_ids": [929, 104, 102],
            "truncated_to_reply_cap": False,
        }
    ]
    # Injected tokens never trigger a model call: the model runs after 7 only once, on the token 102 context.
    assert record["model_call_count"] == 7


def test_strip929_drops_only_the_leading_token():
    record = _decode(MODE_STRIP929)
    assert record["generated_token_ids"] == [6, 106, 111, 107, 7, 104, 102, 103, 5]
    assert record["origins"] == [M, M, M, M, M, R, R, P, M]
    assert record["injections"][0]["token_ids"] == [104, 102]
    assert record["injections"][0]["generated_start_index"] == 5


def test_reply_cap_truncates_injected_tokens_and_is_marked():
    record = _decode(MODE_SHIPPED_INJECTION, contract=_contract(max_new_tokens=6))
    assert record["generated_token_ids"] == [6, 106, 111, 107, 7, 929]
    assert record["origins"] == [M, M, M, M, M, R]
    assert record["injections"][0]["truncated_to_reply_cap"] is True
    assert record["ended"] is False


def test_wrong_expression_is_scored_incorrect_and_missing_expression_is_incorrect_not_unscored():
    wrong = _decode(MODE_NO_INJECTION, gold="41")
    assert wrong["expression_correct"] is False
    no_expression = decode_row_under_mode(
        model=BigramModel({2: END_TOKEN_ID}),
        tokenizer=SyntheticTokenizer(),
        row_id="silent",
        prompt_token_ids=PROMPT,
        gold_result="42",
        decode_mode=MODE_NO_INJECTION,
        contract=_contract(),
    )
    assert no_expression["first_expression"] is None
    assert no_expression["expression_correct"] is False


def test_missing_gold_is_unscored_null_not_false():
    record = _decode(MODE_NO_INJECTION, gold=None)
    assert record["expression_correct"] is None


# ---------- origin ledger exactness and injected tokens ----------


def test_origin_ledger_matches_hand_built_injection_positions():
    ledger = origin_ledger(_decode(MODE_STRIP929))
    assert [(entry["generated_index"], entry["origin"]) for entry in ledger] == [
        (0, M),
        (1, M),
        (2, M),
        (3, M),
        (4, M),
        (5, R),
        (6, R),
        (7, P),
        (8, M),
    ]


def test_injected_ids_present_in_prompt_are_never_labelled_prompt_copied():
    # 104 and 102 are in the prompt, and the runtime injects them. Each mode must keep them runtime_injected.
    for mode, expected_prompt_copied, expected_runtime in (
        (MODE_NO_INJECTION, 1, 0),
        (MODE_SHIPPED_INJECTION, 1, 3),
        (MODE_STRIP929, 1, 2),
    ):
        summary = summarize_by_mode([_decode(mode)], expected_row_ids=["row-6x7"], modes=[mode])[mode]
        assert summary["prompt_copied_token_count"] == expected_prompt_copied, mode
        assert summary["runtime_injected_token_count"] == expected_runtime, mode


def test_model_predicted_counts_exclude_runtime_injected_digits():
    summary = summarize_by_mode(
        [_decode(MODE_SHIPPED_INJECTION)], expected_row_ids=["row-6x7"], modes=[MODE_SHIPPED_INJECTION]
    )[MODE_SHIPPED_INJECTION]
    # 6 model_generated + 1 prompt_copied; the 3 injected digits are not model predictions.
    assert summary["model_predicted_token_count"] == 7
    assert summary["runtime_injected_token_count"] == 3


# ---------- parity with the shipped runtime (independent oracle) ----------


@pytest.mark.parametrize("constraint_mode", [None, "numbers"])
@pytest.mark.parametrize("max_new_tokens", [45, 6])
@pytest.mark.parametrize(
    ("decode_mode", "keep_leading_space"),
    [(MODE_SHIPPED_INJECTION, True), (MODE_STRIP929, False)],
)
def test_injecting_modes_reproduce_generate_chat_reply_streams(
    decode_mode, keep_leading_space, constraint_mode, max_new_tokens
):
    contract = _contract(calc_constraint_mode=constraint_mode, max_new_tokens=max_new_tokens)
    mine = _decode(decode_mode, contract=contract)
    oracle = generate_chat_reply(
        BigramModel(NEXT_TOKEN_BY_LAST_TOKEN),
        PROMPT,
        SyntheticTokenizer(),
        max_new_tokens=max_new_tokens,
        calc_constraint_mode=constraint_mode,
        keep_result_leading_space=keep_leading_space,
    )
    assert mine["generated_token_ids"] == oracle.generated_token_ids
    assert mine["ended"] == oracle.ended
    assert len(mine["injections"]) == len(oracle.injections)
    for ours, theirs in zip(mine["injections"], oracle.injections, strict=True):
        assert ours["generated_start_index"] == theirs["after_generated_token_index"] + 1
        assert ours["token_ids"] == theirs["injected_token_ids"]


# ---------- batch runner and record validation ----------


def test_runner_decodes_same_rows_under_each_mode_and_records_are_valid():
    rows = [
        {"row_id": "row-6x7", "prompt_token_ids": PROMPT, "gold_result": "42"},
        {"row_id": "row-unscored", "prompt_token_ids": PROMPT, "gold_result": None},
    ]
    records = decode_rows_under_modes(
        rows,
        model=BigramModel(NEXT_TOKEN_BY_LAST_TOKEN),
        tokenizer=SyntheticTokenizer(),
        modes=DECODE_MODES,
        contract=_contract(),
    )
    assert len(records) == 6
    assert {record["decode_mode"] for record in records} == set(DECODE_MODES)
    for record in records:
        validate_record(record)


def test_tampered_injected_token_origin_is_rejected():
    record = _decode(MODE_SHIPPED_INJECTION)
    record["origins"][5] = M  # relabel an injected 929 as a model choice
    with pytest.raises(ValueError, match="runtime_injected"):
        validate_record(record)


def test_tampered_injected_token_identity_is_rejected():
    record = _decode(MODE_STRIP929)
    record["generated_token_ids"][5] = 999
    with pytest.raises(ValueError, match="do not match"):
        validate_record(record)


def test_unknown_mode_alias_is_refused():
    with pytest.raises(ValueError, match="unknown decode mode"):
        _decode("keep929")


def test_duplicate_row_ids_are_refused():
    row = {"row_id": "same", "prompt_token_ids": PROMPT, "gold_result": "42"}
    with pytest.raises(ValueError, match="duplicate row_id"):
        decode_rows_under_modes(
            [row, dict(row)],
            model=BigramModel(NEXT_TOKEN_BY_LAST_TOKEN),
            tokenizer=SyntheticTokenizer(),
            modes=[MODE_NO_INJECTION],
            contract=_contract(),
        )


def test_device_label_is_refused_by_the_contract():
    with pytest.raises(ValueError, match="measurement_label"):
        _contract(measurement_label="[device]")


def test_non_integer_logits_are_refused():
    class FloatModel:
        def forward(self, token_ids):
            return np.zeros(VOCABULARY_SIZE, dtype=np.float64)

    with pytest.raises(TypeError, match="integer"):
        decode_row_under_mode(
            model=FloatModel(),
            tokenizer=SyntheticTokenizer(),
            row_id="float",
            prompt_token_ids=PROMPT,
            gold_result="42",
            decode_mode=MODE_NO_INJECTION,
            contract=_contract(),
        )


# ---------- mode separation, pooling, null versus zero ----------


def _all_mode_records() -> list[dict]:
    return [_decode(mode) for mode in DECODE_MODES]


def test_default_summary_is_one_entry_per_mode_and_never_pooled():
    summaries = summarize_by_mode(_all_mode_records(), expected_row_ids=["row-6x7"])
    assert set(summaries) == set(DECODE_MODES)
    assert all(summary["pooled_across_modes"] is False for summary in summaries.values())
    assert all(summary["expression_correct_rate"] == 1.0 for summary in summaries.values())


def test_pooling_is_refused_unless_explicitly_requested():
    with pytest.raises(ValueError, match="refused"):
        summarize_pooled_across_modes(_all_mode_records(), expected_row_ids=["row-6x7"])
    pooled = summarize_pooled_across_modes(
        _all_mode_records(), expected_row_ids=["row-6x7"], pooling_explicitly_requested=True
    )
    assert pooled["pooled_across_modes"] is True
    assert pooled["scored_row_count"] == 3
    assert pooled["correct_row_count"] == 3


def test_missing_mode_is_unknown_not_zero():
    records = [_decode(MODE_NO_INJECTION), _decode(MODE_SHIPPED_INJECTION)]
    summaries = summarize_by_mode(records, expected_row_ids=["row-6x7"])
    missing = summaries[MODE_STRIP929]
    assert missing["recorded_row_count"] == 0
    assert missing["unknown_row_count"] == 1
    assert missing["scored_row_count"] == 0
    assert missing["expression_correct_rate"] is None  # undefined denominator, not 0.0
    joined = join_outcomes_by_row(records, expected_row_ids=["row-6x7"], modes=DECODE_MODES)
    assert joined["row-6x7"][MODE_STRIP929] is None
    assert joined["row-6x7"][MODE_NO_INJECTION] is True


def test_false_outcome_is_distinct_from_unknown_in_the_join():
    wrong = _decode(MODE_NO_INJECTION, gold="41")
    joined = join_outcomes_by_row([wrong], expected_row_ids=["row-6x7"], modes=[MODE_NO_INJECTION])
    assert joined["row-6x7"][MODE_NO_INJECTION] is False


def test_all_unscored_mode_has_null_rate_not_zero():
    unscored = _decode(MODE_NO_INJECTION, gold=None)
    summary = summarize_by_mode([unscored], expected_row_ids=["row-6x7"], modes=[MODE_NO_INJECTION])[MODE_NO_INJECTION]
    assert summary["scored_row_count"] == 0
    assert summary["unscored_row_count"] == 1
    assert summary["expression_correct_rate"] is None


def test_mixed_contracts_within_one_summary_are_a_mode_mismatch():
    record_a = _decode(MODE_SHIPPED_INJECTION, contract=_contract(max_new_tokens=45))
    record_b = _decode(MODE_SHIPPED_INJECTION, contract=_contract(max_new_tokens=6))
    with pytest.raises(ValueError, match="mode mismatch between rows"):
        summarize_by_mode([record_a, record_b], expected_row_ids=["row-6x7"], modes=[MODE_SHIPPED_INJECTION])


def test_conflicting_duplicate_record_is_refused_and_identical_duplicate_is_tolerated():
    record = _decode(MODE_NO_INJECTION)
    summarize_by_mode([record, dict(record)], expected_row_ids=["row-6x7"], modes=[MODE_NO_INJECTION])
    conflicting = dict(record, expression_correct=False)
    with pytest.raises(ValueError, match="conflicting duplicate"):
        summarize_by_mode([record, conflicting], expected_row_ids=["row-6x7"], modes=[MODE_NO_INJECTION])


def test_records_for_rows_outside_the_expected_set_are_refused():
    with pytest.raises(ValueError, match="outside expected_row_ids"):
        summarize_by_mode([_decode(MODE_NO_INJECTION)], expected_row_ids=["other-row"], modes=[MODE_NO_INJECTION])


def test_cli_reports_by_mode_and_pools_only_with_the_flag(tmp_path, capsys):
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in _all_mode_records()) + "\n", encoding="utf-8")
    assert dm._cli([f"--records={path}"]) == 0
    default_output = json.loads(capsys.readouterr().out)
    assert set(default_output["by_mode"]) == set(DECODE_MODES)
    assert "pooled" not in default_output
    assert dm._cli([f"--records={path}", "--pool-across-modes"]) == 0
    assert json.loads(capsys.readouterr().out)["pooled"]["pooled_across_modes"] is True
