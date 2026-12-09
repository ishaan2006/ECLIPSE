import random
from pathlib import Path

import pytest

spm = pytest.importorskip("sentencepiece")

from reference.stage3_tool_constraint import load_tok_v1_pieces
from reference.stage3_tool_eval import (
    GoldReplayModel,
    evaluate_with_gold_replay,
    gold_ids_for,
    load_rows,
    row_fits_caps,
    score_row,
    summarize,
)
from reference.stage3_tool_runtime import (
    conversation_segments,
    encode_segments,
    front_end_call_for,
    generate_tool_reply,
    last_result_before_final_reply,
    split_calc_spans,
)

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = spm.SentencePieceProcessor(model_file=str(ROOT / "datasets/stage3_tok_v1/tok_v1.model"))
PIECES = load_tok_v1_pieces(ROOT / "datasets/stage3_tok_v1/tok_v1.vocab")
ROWS = load_rows()


def test_split_calc_spans_masks_the_tool_result_and_tracks_ans():
    pieces, rest, last = split_calc_spans("<calc>solve 2x+1=7</calc>x=3. so x is 3. <calc>ans*2</calc>6.")
    assert next((b, c, i) for b, c, i in pieces) == ("", "<calc>solve 2x+1=7</calc>", "x=3")
    assert pieces[1][2] == "6" and rest == "." and last.injected_text == "6"


def test_segments_follow_the_training_encoder_for_a_followup():
    row = next(r for r in ROWS if r["gold"]["behavior"] == "followup")
    prompt, reply, users = conversation_segments(row)
    assert prompt[0] in ("<ste>", "<normal>") and prompt[-1] == "<bot>"
    assert reply[-1] == ("<end>", False) and any(flag for _, flag in reply)  # one injected result segment
    assert last_result_before_final_reply(row).injected_text == str(row["gold"]["previous_result"])
    assert len(users) == 2


def test_gold_replay_scores_every_feasible_row_and_never_falls_back():
    rng = random.Random(7)
    sample = rng.sample([r for r in ROWS if r["gold"]["behavior"] != "check"], 160)
    results = evaluate_with_gold_replay(sample, TOKENIZER, PIECES)
    summary = summarize(results)
    failures = [r["id"] for r in results if r["ok"] is False and r["feasible"]]
    assert failures == []
    assert summary["constraint_fallback_rate"] == 0.0
    assert summary["translation_exact"] == 1.0


def test_rows_with_a_reply_over_the_cap_are_flagged_infeasible_not_failed():
    over = [r for r in ROWS if not row_fits_caps(r, TOKENIZER)]
    assert over and all(r["category"] != "chat" for r in over)
    row = next(r for r in over if r["gold"]["behavior"] == "tool")
    gold_ids, _ = gold_ids_for(row, TOKENIZER)
    prompt, _, _ = conversation_segments(row)
    reply = generate_tool_reply(GoldReplayModel(gold_ids), encode_segments(TOKENIZER, prompt), TOKENIZER, PIECES)
    assert not reply.ended and len(reply.generated_token_ids) == 45  # the cap cuts it off before <end>


def test_typed_front_end_puts_the_call_in_without_the_model():
    row = next(r for r in ROWS if r["gold"]["path"] == "front_end" and r["gold"]["behavior"] == "typed")
    gold_ids, _ = gold_ids_for(row, TOKENIZER)
    prompt, _, users = conversation_segments(row)
    call = front_end_call_for(users[-1]["text"])
    assert call == row["gold"]["calls"][0]["code"]
    reply = generate_tool_reply(GoldReplayModel(gold_ids), encode_segments(TOKENIZER, prompt), TOKENIZER, PIECES, front_end_call=call)
    assert reply.front_end_call == call and score_row(row, reply)["ok"]


def test_a_wrong_call_and_a_missing_refusal_are_scored_as_failures():
    tool_row = next(r for r in ROWS if r["gold"]["behavior"] == "tool")
    refuse_row = next(r for r in ROWS if r["gold"]["behavior"] == "refuse")

    class Reply:
        def __init__(self, text, injections, ended=True, tail=""):
            self.text, self.injections, self.ended, self.tail_text = text, injections, ended, tail

    wrong = Reply("<calc>1+1</calc> 2 .", [{"call": "1+1", "result_text": "2", "approx": False}], tail=".")
    assert score_row(tool_row, wrong)["ok"] is False
    answered = Reply("9", [{"call": "3*3", "result_text": "9", "approx": False}], tail="")
    assert score_row(refuse_row, answered)["ok"] is False
