"""Deterministic arithmetic augmentation never overlaps active prompts [host]."""
import random

import sentencepiece as spm

from reference.stage3_calc_evaluator import evaluate_expression_or_error
from train.generate_digit_length_variety_chat import (
    ROOT,
    draw_operand_with_exact_digit_count,
    generate_candidate_rows,
    validate_rows,
)


def test_seeded_rows_have_evaluator_answers_and_varied_digits():
    rows = generate_candidate_rows(random.Random(42), 200)
    assert rows == generate_candidate_rows(random.Random(42), 200)
    assert rows != generate_candidate_rows(random.Random(43), 200)
    for row in rows:
        reply = row['turns'][1]['text']
        expression = reply.split('<calc>')[1].split('</calc>')[0]
        assert reply.split('</calc>')[1].startswith(evaluate_expression_or_error(expression))
    for digits in range(1, 7):
        assert len(str(draw_operand_with_exact_digit_count(random.Random(42), digits))) == digits


def test_filters_exclude_active_prompts_and_duplicates():
    processor = spm.SentencePieceProcessor(model_file=str(ROOT / 'datasets/stage3_tok_v1/tok_v1.model'))
    rows = generate_candidate_rows(random.Random(42), 100)
    forbidden = {rows[0]['turns'][0]['text']}
    kept, rejected = validate_rows(rows + rows, processor, forbidden)
    prompts = [row['turns'][0]['text'] for row in kept]
    assert not forbidden.intersection(prompts)
    assert len(prompts) == len(set(prompts))
    assert rejected['overlaps_existing_prompt'] >= 2
    assert rejected['duplicate'] > 0
