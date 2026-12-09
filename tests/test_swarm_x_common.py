import pytest

from tools.ffn_observatory.research import swarm_x_common as c


def test_build_sequence_drops_final_end_token():
    end = c.END_TOKEN_ID
    assert c.build_sequence([5, 6], [7, end]) == [5, 6, 7]
    assert c.build_sequence([5, 6], [7, 8]) == [5, 6, 7, 8]


def test_build_sequence_keeps_only_last_128_tokens_like_generation():
    full = c.build_sequence(list(range(100)), list(range(50)))
    assert len(full) == 128
    assert full[-1] == 49


def test_unknown_decode_mode_is_rejected():
    with pytest.raises(ValueError):
        c.greedy_reply_ids(None, None, [1], user_text="1+1", mode="sampled", device="cpu")


ROWS = [
    {"bank_identifier": "layer:0/routed:0", "neuron_index": "0", "activation_count": "0", "bank_opportunities": "9"},
    {"bank_identifier": "layer:0/routed:0", "neuron_index": "1", "activation_count": "3", "bank_opportunities": "9"},
    {"bank_identifier": "layer:0/routed:1", "neuron_index": "0", "activation_count": "0", "bank_opportunities": "0"},
]


def test_silent_set_excludes_neurons_with_zero_opportunities():
    assert c.silent_neuron_set(ROWS) == {("layer:0/routed:0", 0)}


def test_layer_expert_share_and_tv():
    rows = [
        {"bank_identifier": "layer:0/routed:0", "layer_index": "0", "bank_kind": "routed", "neuron_index": "0",
         "bank_opportunities": "6", "activation_count": "1", "saturation_count": "1"},
        {"bank_identifier": "layer:0/routed:0", "layer_index": "0", "bank_kind": "routed", "neuron_index": "1",
         "bank_opportunities": "6", "activation_count": "2", "saturation_count": "0"},
        {"bank_identifier": "layer:0/routed:1", "layer_index": "0", "bank_kind": "routed", "neuron_index": "0",
         "bank_opportunities": "2", "activation_count": "0", "saturation_count": "0"},
    ]
    share = c.layer_expert_share(rows)
    assert share[0] == {"layer:0/routed:0": 0.75, "layer:0/routed:1": 0.25}
    other = {0: {"layer:0/routed:0": 0.25, "layer:0/routed:1": 0.75}}
    assert c.total_variation(share[0], other[0]) == pytest.approx(0.5)
    assert c.layer_saturation_rate(rows)[0] == pytest.approx(1 / 3)


def test_top_bank_share_differences_ranks_by_absolute_difference():
    first = {0: {"layer:0/routed:0": 0.75, "layer:0/routed:1": 0.25}, 1: {"layer:1/routed:0": 1.0}}
    second = {0: {"layer:0/routed:0": 0.25, "layer:0/routed:1": 0.75}, 1: {"layer:1/routed:0": 1.0}}
    top = c.top_bank_share_differences(first, second, limit=2)
    assert top[0]["bank"] in ("layer:0/routed:0", "layer:0/routed:1")
    assert abs(top[0]["difference"]) == pytest.approx(0.5)
    assert abs(top[0]["difference"]) >= abs(top[1]["difference"])
    assert len(top) == 2


def test_jaccard_of_sets():
    assert c.jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert c.jaccard(set(), set()) == 1.0
