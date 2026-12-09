"""[host-int] The training loader masks every injected tool result, not only integers. Needs torch (train/stage3_dataset)."""
from pathlib import Path

import pytest

pytest.importorskip("torch")
spm = pytest.importorskip("sentencepiece")
from train.stage3_dataset import encode_conversation_with_bot_and_calc_mask, split_calc_spans

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def processor():
    return spm.SentencePieceProcessor(model_file=str(ROOT / "datasets/stage3_tok_v1/tok_v1.model"))


def _decode_masked(processor, row):
    encoded = encode_conversation_with_bot_and_calc_mask(row, processor)
    masked = [t for t, m in zip(encoded.token_ids, encoded.loss_mask) if not m]
    return processor.decode(masked)


def _row(*turns):
    return {"style": "ste", "turns": [{"role": "user" if i % 2 == 0 else "bot", "text": t} for i, t in enumerate(turns)]}


@pytest.mark.parametrize("bot,injected", [
    ("<calc>solve 2x+5=17</calc>x=6. the number is 6.", "x=6"),
    ("<calc>fac x^2-5x+6</calc>(x-2)(x-3).", "(x-2)(x-3)"),
    ("<calc>int x^3</calc>0.25x^4+C.", "0.25x^4+C"),
    ("<calc>conv 96 in ft</calc>8 ft.", "8 ft"),
    ("<calc>sin(30)</calc>no trig I cannot do trig yet.", "no trig"),
    ("<calc>10/0</calc>ERR zero You cannot divide by zero.", "ERR zero"),
])
def test_tool_results_are_masked(processor, bot, injected):
    masked = _decode_masked(processor, _row("some question", bot))
    assert injected in masked
    # the words the model writes itself stay trainable
    assert "cannot" not in masked and "number is" not in masked


def test_call_and_reply_text_stay_trainable(processor):
    row = _row("convert 96 inches to feet", "<calc>conv 96 in ft</calc>8 ft.")
    encoded = encode_conversation_with_bot_and_calc_mask(row, processor)
    trained = processor.decode([t for t, m in zip(encoded.token_ids, encoded.loss_mask) if m])
    assert "conv 96 in ft" in trained and "8 ft" not in trained


def test_ans_uses_the_conversation_history():
    pieces, rest, _last = split_calc_spans("<calc>ans*5</calc>210.", split_calc_spans("<calc>7*6</calc>42")[2])
    assert pieces[0][2] == "210" and rest == "."


def test_old_integer_rows_encode_as_before(processor):
    row = _row("what is 516 times 929", "<calc>516*929</calc>479364. That is the answer.")
    masked = _decode_masked(processor, row)
    assert "479364" in masked and "That is" not in masked
