"""Conservative scope routing and deterministic Think Harder refusals [host-int]."""
import json
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm

from reference.stage3_think_harder import think_harder_pre_decision
from reference.stage3_tool_constraint import load_tok_v1_pieces
from reference.stage3_tool_runtime import encode_segments, generate_tool_reply


@pytest.mark.parametrize('question', [
    'what is the capital of France', 'who was the first president',
    'who wrote The Hobbit?', 'when did the moon landing happen',
    'what language do they speak in Norway', 'what is the largest ocean',
    'why is the sky blue?', 'where was Einstein born?',
    'what is the weather in Paris today', 'translate I have 5 apples into French',
    'write a poem about the perimeter of a garden', 'what is your favorite number',
    'who won the game last night', 'should I quit my job',
])
def test_out_of_scope_returns_a_complete_refusal(question):
    decision = think_harder_pre_decision(f'<ste><user>{question}<bot>', None, 6, None)
    assert isinstance(decision, str) and 'cannot' in decision.lower()
    assert '<calc>' not in decision


@pytest.mark.parametrize('question, expected', [
    ('what is 3+4', None), ('who has more, 3 apples or 5 apples', None),
    ('what is the largest root of x^2-5x+6=0', None),
    ('what is the capital after 3 years at 5 percent interest', None),
    ('how many inches is that', None), ('solve x^2+1=0', None),
    ('integrate x^2 from 0 to 3', None), ('hello', None),
    ('what can you do', None), ('what is ans plus 2', None),
    ('a weather station records 3 cm of rain then 4 cm. what is the total', None),
    ('a rectangle is 3 cm long and 4 cm wide. what is its perimeter', 6),
])
def test_supported_or_uncertain_requests_keep_existing_routing(question, expected):
    assert think_harder_pre_decision(f'<user>{question}<bot>', None, 6, None) == expected


def test_only_latest_user_turn_controls_refusal():
    prompt = '<user>who wrote Hamlet<bot>cannot answer<end><user>3+4<bot>'
    assert think_harder_pre_decision(prompt, None, 6, None) is None


def test_locked_factual_prompts_all_route_to_refusal_without_changing_gold():
    rows = [json.loads(line) for line in Path('golden/stage3_toolset/test_v4.jsonl').read_text().splitlines()]
    facts = [row for row in rows if row['category'] == 'fact_question']
    assert len(facts) == 20
    for row in facts:
        question = row['turns'][0]['text']
        assert isinstance(think_harder_pre_decision(f'<user>{question}<bot>', None, 6, None), str)


@pytest.mark.parametrize('cap', [0, 1, 45])
def test_refusal_ends_without_a_tool_call_even_if_model_wants_calc(cap):
    tokenizer = spm.SentencePieceProcessor(model_file='datasets/stage3_tok_v1/tok_v1.model')
    pieces = load_tok_v1_pieces(Path('datasets/stage3_tok_v1/tok_v1.vocab'))

    class CalcModel:
        def forward(self, context):
            logits = np.zeros(1024, dtype=np.int64)
            logits[6] = 1000
            return logits

    prompt = encode_segments(tokenizer, ['<ste>', '<user>who was the first president', '<bot>'])
    reply = generate_tool_reply(CalcModel(), prompt, tokenizer, pieces, think_harder=True, max_new_tokens=cap)
    assert not reply.injections and reply.spans == 0
    assert len(reply.generated_token_ids) <= cap
    assert reply.ended == (cap > 0)
    if cap == 45:
        assert 'cannot' in reply.text.lower() and reply.tail_text == reply.text
