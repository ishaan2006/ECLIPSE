"""D2 and D1 bridge tools: acceptance tests on small, hand-checked examples [host].

Covers the read-only checkpoint loader and F66 weight composition, the attention and residual capture used by O14 and D1,
the probe token layout, the D1 labels and probe plan (with its shuffled-label control), and the eval-path refusals.
Tiny randomly initialised models are used only to check shapes and identities. No shipped checkpoint is read, no D1 or D2
run is made, and no eval file is read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch

from tools.ffn_observatory.research.attention_view import attention_view_for_digit_queries
from tools.ffn_observatory.research.copy_alignment import align_expression_digits
from tools.ffn_observatory.research.copy_head_scorer import score_copy_heads
from tools.ffn_observatory.research.d1_copy_probe import (
    check_not_eval_path,
    copy_labels_from_alignment,
    d1_rows_for_side,
    run_d1_probe_plan,
)
from tools.ffn_observatory.research.student_attention_capture import (
    attention_probabilities_from_layer_input,
    run_student_once_and_capture,
)
from tools.ffn_observatory.research.student_copy_weights import (
    compose_copy_weights_for_scorer,
    effective_int8_weight,
    load_student_read_only,
)
from tools.ffn_observatory.research.student_probe_tokens import (
    check_layout_against_texts,
    encode_probe_side,
    expression_digit_queries,
    run_level_source_key_sets,
)
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH
from train.stage3_model import PowerOfTwoInt8Linear, SequenceCausalAttentionLayer, Stage3Config, Stage3LanguageModel

ATTENTION_LAYER_INDEX = 3


def tiny_config(*, qat: bool) -> Stage3Config:
    return Stage3Config(
        vocab_size=1024,
        width=4,
        num_layers=4,
        layer_types=("mingru", "mingru", "mingru", "attn"),
        kv_dim=2,
        expert_hidden=4,
        expert_count=2,
        top_k_mask=2,
        shared_anchor_units=0,
        per_layer_embeddings=False,
        use_copy_operator=False,
        class_factored_head=True,
        qat=qat,
        max_seq_len=16,
    )


def tiny_student(*, qat: bool, seed: int = 0) -> Stage3LanguageModel:
    torch.manual_seed(seed)
    model = Stage3LanguageModel(tiny_config(qat=qat))
    model.eval()
    return model


@pytest.fixture(scope="module")
def processor() -> spm.SentencePieceProcessor:
    if not Path(DEFAULT_TOKENIZER_PATH).exists():
        pytest.skip(f"tokenizer not present at {DEFAULT_TOKENIZER_PATH}")
    return spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))


# F66 weight composition --------------------------------------------------------------------------------------------

def test_effective_weight_is_the_int8_code_over_its_power_of_two_scale_with_clamping() -> None:
    layer = PowerOfTwoInt8Linear(in_features=2, out_features=1, qat=True)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, -0.25]]))
    # max |w| = 0.5 gives shift 8 (scale 256). 0.5 * 256 = 128 clamps to 127; -0.25 * 256 = -64 is exact.
    np.testing.assert_allclose(effective_int8_weight(layer), np.array([[127 / 256, -64 / 256]]))


def test_composed_unembedding_adds_each_class_row_to_its_32_token_rows() -> None:
    model = tiny_student(qat=False)
    with torch.no_grad():
        for class_index in range(32):
            model.class_head.weight[class_index] = torch.tensor([float(class_index + 1), 0.0, 0.0, 0.0])
        model.token_head.weight.zero_()
    composed = compose_copy_weights_for_scorer(model, ATTENTION_LAYER_INDEX)
    unembedding = composed["unembedding"]
    np.testing.assert_allclose(unembedding[0], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(unembedding[31], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(unembedding[32], [2.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(unembedding[1023], [32.0, 0.0, 0.0, 0.0])


def test_composed_unembedding_reproduces_the_model_head_on_a_residual_vector() -> None:
    model = tiny_student(qat=False, seed=1)
    composed = compose_copy_weights_for_scorer(model, ATTENTION_LAYER_INDEX)
    residual = torch.tensor([0.5, -1.0, 2.0, 0.25])
    with torch.no_grad():
        class_logits = model.class_head(residual).numpy()
        token_logits = model.token_head(residual).numpy()
    model_logits = np.repeat(class_logits, 32) + token_logits  # logit[v] = class[v // 32] + token[v]
    np.testing.assert_allclose(composed["unembedding"] @ residual.numpy(), model_logits, atol=1e-5)


def test_ov_matrix_is_output_weight_times_value_weight_and_acts_on_the_residual_by_hand() -> None:
    model = tiny_student(qat=False)
    attention = model.sequence_mixers[ATTENTION_LAYER_INDEX]
    with torch.no_grad():
        attention.v_proj.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]))  # [kv=2, width=4]
        attention.o_proj.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]))  # [width=4, kv=2]
    composed = compose_copy_weights_for_scorer(model, ATTENTION_LAYER_INDEX)
    expected_ov = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(composed["ov_matrices"][0], expected_ov)
    x = torch.tensor([1.0, 1.0, 1.0, 1.0])
    with torch.no_grad():
        through_layer = attention.o_proj(attention.v_proj(x)).numpy()  # hand: v = [1, 2], o = [1, 2, 0, 0]
    np.testing.assert_allclose(through_layer, [1.0, 2.0, 0.0, 0.0])
    np.testing.assert_allclose(expected_ov @ np.ones(4), through_layer)


def test_composition_feeds_the_scorer_with_one_head_and_no_positional_score() -> None:
    composed = compose_copy_weights_for_scorer(tiny_student(qat=True), ATTENTION_LAYER_INDEX)
    assert composed["head_count"] == 1
    assert composed["ov_matrices"].shape == (1, 4, 4)
    assert composed["unembedding"].shape == (1024, 4)
    report = score_copy_heads(
        embedding=composed["embedding"], unembedding=composed["unembedding"], ov_matrices=composed["ov_matrices"]
    )
    assert report.ranking == (0,)
    assert report.positional_status == "unavailable"


def test_composition_refuses_a_layer_that_is_not_attention() -> None:
    with pytest.raises(TypeError, match="not an attention layer"):
        compose_copy_weights_for_scorer(tiny_student(qat=True), 0)


def test_loader_reads_the_checkpoint_without_changing_its_bytes(tmp_path: Path) -> None:
    model = tiny_student(qat=True, seed=2)
    checkpoint = tmp_path / "student.pt"
    config_path = tmp_path / "config.json"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    config_path.write_text(json.dumps({"config": tiny_config(qat=True).to_dict()}), encoding="utf-8")
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    loaded = load_student_read_only(checkpoint, config_path)
    after = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert before == after
    torch.testing.assert_close(loaded.token_embedding.weight, model.token_embedding.weight)
    assert all(not parameter.requires_grad for parameter in loaded.parameters())
    assert loaded.training is False


# O14 capture ------------------------------------------------------------------------------------------------------

def test_attention_is_uniform_over_the_causal_prefix_when_query_and_key_weights_are_zero() -> None:
    layer = SequenceCausalAttentionLayer(width=4, kv_dim=2, qat=False)
    with torch.no_grad():
        layer.q_proj.weight.zero_()
        layer.k_proj.weight.zero_()
    probabilities = attention_probabilities_from_layer_input(layer, torch.randn(5, 4))
    assert probabilities.shape == (1, 5, 5)
    for query in range(5):
        np.testing.assert_allclose(probabilities[0, query, : query + 1], 1.0 / (query + 1))
        np.testing.assert_allclose(probabilities[0, query, query + 1 :], 0.0)


def test_recomputed_probabilities_reproduce_the_layer_output_when_not_quantized() -> None:
    torch.manual_seed(3)
    layer = SequenceCausalAttentionLayer(width=4, kv_dim=2, qat=False)
    x = torch.randn(5, 4)
    with torch.no_grad():
        output = layer(x.unsqueeze(0))[0]
        probabilities = attention_probabilities_from_layer_input(layer, x)[0]
        value = layer.v_proj(x)
        expected_delta = layer.o_proj(torch.tensor(probabilities, dtype=torch.float32) @ value)
    torch.testing.assert_close(output - x, expected_delta, atol=1e-5, rtol=1e-5)


def test_capture_returns_one_residual_per_layer_and_the_causal_attention_probabilities() -> None:
    model = tiny_student(qat=True)
    token_ids = [5, 6, 7]
    residuals, probabilities = run_student_once_and_capture(model, token_ids, ATTENTION_LAYER_INDEX)
    assert len(residuals) == 4
    assert all(residual.shape == (3, 4) for residual in residuals)
    with torch.no_grad():
        embedded = model.token_embedding.weight[torch.tensor(token_ids)].numpy()
    np.testing.assert_allclose(residuals[0], embedded, atol=1e-6)
    assert probabilities.shape == (1, 3, 3)
    np.testing.assert_allclose(probabilities[0].sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.triu(probabilities[0], k=1), 0.0)


def test_capture_refuses_an_empty_or_overlong_sequence() -> None:
    model = tiny_student(qat=True)
    with pytest.raises(ValueError, match="must not be empty"):
        run_student_once_and_capture(model, [], ATTENTION_LAYER_INDEX)
    with pytest.raises(ValueError, match="max_seq_len"):
        run_student_once_and_capture(model, list(range(20)), ATTENTION_LAYER_INDEX)


def test_pointer_hit_on_uniform_attention_follows_the_smallest_index_rule() -> None:
    layer = SequenceCausalAttentionLayer(width=4, kv_dim=2, qat=False)
    with torch.no_grad():
        layer.q_proj.weight.zero_()
        layer.k_proj.weight.zero_()
    probabilities = attention_probabilities_from_layer_input(layer, torch.randn(4, 4))
    # Query 3 attends uniformly to keys 0..3 (0.25 each). The tie resolves to key 0.
    hit_view = attention_view_for_digit_queries(probabilities, {3: frozenset({0})}).per_head_per_query[0][3]
    assert hit_view.argmax_key == 0 and hit_view.pointer_hit is True
    miss_view = attention_view_for_digit_queries(probabilities, {3: frozenset({2})}).per_head_per_query[0][3]
    assert miss_view.pointer_hit is False
    mass_view = attention_view_for_digit_queries(probabilities, {3: frozenset({0, 2})}).per_head_per_query[0][3]
    assert mass_view.source_attention_mass == pytest.approx(0.5)


# Probe token layout -----------------------------------------------------------------------------------------------

def test_probe_side_locates_the_expression_and_prompt_digit_runs(processor) -> None:
    layout = encode_probe_side(user_text="what is 351 + 90", bot_text="<calc>351+90</calc>441.", processor=processor)
    assert tuple(run.literal for run in layout.expression_runs) == ("351", "90")
    assert tuple(run.literal for run in layout.prompt_runs) == ("351", "90")
    for run in layout.expression_runs + layout.prompt_runs:
        pieces = "".join(processor.id_to_piece(layout.token_ids[position]) for position in run.token_positions)
        assert pieces == run.literal
    open_position = layout.token_ids.index(6)
    close_position = layout.token_ids.index(7)
    assert all(open_position < position < close_position
               for run in layout.expression_runs for position in run.token_positions)


def test_each_expression_digit_has_its_query_one_token_before_it(processor) -> None:
    layout = encode_probe_side(user_text="what is 351 + 90", bot_text="<calc>351+90</calc>441.", processor=processor)
    queries = expression_digit_queries(layout)
    assert len(queries) == 5
    for query in queries:
        assert query.query_position == query.digit_token_position - 1
        run = layout.expression_runs[query.expression_run_index]
        assert processor.id_to_piece(layout.token_ids[query.digit_token_position]) == run.literal[
            query.digit_index_within_run
        ]


def test_copied_runs_keep_every_token_of_their_prompt_run_as_the_source(processor) -> None:
    layout = encode_probe_side(user_text="what is 351 + 90", bot_text="<calc>351+90</calc>441.", processor=processor)
    alignment = align_expression_digits(expression=layout.expression, prompt_text="what is 351 + 90")
    queries = expression_digit_queries(layout)
    key_sets = run_level_source_key_sets(layout, alignment, queries)
    first_run_query = queries[0]
    second_run_query = queries[3]
    assert key_sets[first_run_query.query_position] == frozenset(layout.prompt_runs[0].token_positions)
    assert len(key_sets[first_run_query.query_position]) == 3
    assert key_sets[second_run_query.query_position] == frozenset(layout.prompt_runs[1].token_positions)
    assert len(key_sets[second_run_query.query_position]) == 2


def test_derived_runs_get_an_empty_source_set(processor) -> None:
    layout = encode_probe_side(user_text="what is 351 + 90", bot_text="<calc>441</calc>441.", processor=processor)
    alignment = align_expression_digits(expression="441", prompt_text="what is 351 + 90")
    assert alignment.digits[0].status == "derived"
    query = expression_digit_queries(layout)[0]
    assert run_level_source_key_sets(layout, alignment, (query,))[query.query_position] == frozenset()


def test_layout_check_refuses_a_user_text_that_does_not_match_the_tokens(processor) -> None:
    layout = encode_probe_side(user_text="what is 351 + 90", bot_text="<calc>351+90</calc>441.", processor=processor)
    with pytest.raises(ValueError, match="do not match the user text"):
        check_layout_against_texts(layout, user_text="what is 352 + 90")


# D1 labels and probe plan -----------------------------------------------------------------------------------------

def test_copy_labels_match_a_hand_checked_alignment() -> None:
    alignment = align_expression_digits(expression="351+90", prompt_text="what is 90 + 351")
    # Prompt runs in order: 90 (index 0), 351 (index 1). Expression "351" copies prompt 1, "90" copies prompt 0.
    assert copy_labels_from_alignment(alignment) == [(0, 0, 1), (0, 1, 1), (0, 2, 1), (1, 0, 0), (1, 1, 0)]


def test_ambiguous_runs_are_not_labelled_and_unapproved_prompts_are_refused() -> None:
    ambiguous = align_expression_digits(expression="5+5", prompt_text="what is 5 + 5")
    assert copy_labels_from_alignment(ambiguous) == []
    unapproved = align_expression_digits(expression="351", prompt_text="hello 351")
    with pytest.raises(ValueError, match="approved probe template"):
        copy_labels_from_alignment(unapproved)


def test_d1_rows_for_a_side_carry_the_hand_checked_labels_and_query_positions(processor) -> None:
    layout, rows = d1_rows_for_side(
        family="351+90", side="base", user_text="what is 90 + 351", bot_text="<calc>351+90</calc>441.", processor=processor
    )
    assert [(row.expression_run_index, row.digit_index, row.prompt_number_index) for row in rows] == [
        (0, 0, 1), (0, 1, 1), (0, 2, 1), (1, 0, 0), (1, 1, 0),
    ]
    first_digit_position = layout.expression_runs[0].token_positions[0]
    assert rows[0].query_position == first_digit_position - 1
    assert all(row.probe_family == "351+90" for row in rows)


def test_eval_paths_are_refused_for_d1_inputs_and_outputs() -> None:
    with pytest.raises(ValueError, match="eval"):
        check_not_eval_path("experiments/eval/probes.jsonl")
    with pytest.raises(ValueError, match="eval"):
        check_not_eval_path("results/eval_rows.json")
    assert check_not_eval_path("experiments/D2_copy_head/probes.jsonl") == Path("experiments/D2_copy_head/probes.jsonl")


def _synthetic_d1_dataset(*, family_count: int, rows_per_family: int, seed: int) -> dict:
    """Labels are readable from the features in every family, so the real probe should beat its shuffled control."""
    generator = np.random.default_rng(seed)
    labels = np.tile(np.arange(4), family_count * rows_per_family // 4)
    generator.shuffle(labels)
    features = np.zeros((labels.size, 6))
    features[np.arange(labels.size), labels] = 2.0
    features += generator.normal(scale=0.1, size=features.shape)
    families = np.repeat([f"family_{index}" for index in range(family_count)], rows_per_family)
    families = families[: labels.size]
    return {
        "features_by_layer": [features],
        "prompt_number_labels": labels,
        "digit_index_labels": labels % 3,
        "template_families": families,
    }


def test_d1_plan_reports_the_shuffled_label_control_beside_the_real_probe() -> None:
    dataset = _synthetic_d1_dataset(family_count=6, rows_per_family=40, seed=7)
    results = run_d1_probe_plan(dataset, seed=11, repeats=10)
    prompt_result = results["layer_0"]["prompt_number_index"]
    assert prompt_result["repeats"] == 10
    assert prompt_result["held_out_accuracy_mean"] >= 0.9
    # Single-seed controls on 80 held-out rows swing from 0.0 to about 0.64, so the check is on the mean over seeds.
    assert prompt_result["shuffled_label_control_mean"] <= 0.35
    assert prompt_result["margin_over_control_mean"] >= 0.5
    assert prompt_result["chance_accuracy"] == pytest.approx(0.25)
    assert prompt_result["measurement_label"] == "[host]"
    assert len(prompt_result["per_seed"]) == 10
    assert set(results["layer_0"]) == {"prompt_number_index", "digit_index"}


def test_d1_plan_refuses_zero_repeats() -> None:
    with pytest.raises(ValueError, match="repeats"):
        run_d1_probe_plan(_synthetic_d1_dataset(family_count=6, rows_per_family=40, seed=7), seed=1, repeats=0)


def test_d1_plan_refuses_too_few_template_families() -> None:
    dataset = _synthetic_d1_dataset(family_count=3, rows_per_family=40, seed=8)
    with pytest.raises(ValueError, match="template families"):
        run_d1_probe_plan(dataset, seed=1)
