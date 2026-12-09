"""F12 real-checkpoint prerequisite: legacy embedded configs (checkpoint trained before a config field existed).

S3-T19b/student_best.pt embeds a config without `copy_operator_scalar`. That field was added in commit fa57aac with
default 1.5, the value the earlier code hard-coded. Only that allowlisted key may be absent. Every other mismatch stays
refused. The expected values below are written by hand.
"""

from __future__ import annotations

import json

import pytest
import torch

from tools.ffn_observatory.runner import LEGACY_ABSENT_CONFIG_FIELD_VALUES, load_stage3_model
from train.stage3_model import Stage3Config, Stage3LanguageModel


def _tiny(copy_operator_scalar: float = 1.5) -> Stage3Config:
    return Stage3Config(
        vocab_size=32, width=16, num_layers=2, layer_types=("mingru", "attn"), kv_dim=8, expert_hidden=16,
        expert_count=2, top_k_mask=4, shared_anchor_units=4, class_factored_head=False, qat=True, max_seq_len=16,
        use_copy_operator=True, copy_operator_scalar=copy_operator_scalar,
    )


def _write_case(tmp_path, explicit: Stage3Config, embedded: dict, name: str):
    directory = tmp_path / name
    directory.mkdir()
    config_path = directory / "config.json"
    config_path.write_text(json.dumps({"config": explicit.to_dict()}), encoding="utf-8")
    torch.manual_seed(3)
    model = Stage3LanguageModel(explicit)
    checkpoint = directory / "wrapped.pt"
    torch.save({"arm_name": "legacy-unit", "iteration": 1, "config": embedded,
                "model_state_dict": model.state_dict()}, checkpoint)
    return config_path, checkpoint


def _without(config: Stage3Config, key: str) -> dict:
    document = config.to_dict()
    del document[key]
    return document


def test_allowlist_is_exactly_the_documented_legacy_field() -> None:
    assert LEGACY_ABSENT_CONFIG_FIELD_VALUES == {"copy_operator_scalar": 1.5}


def test_missing_legacy_field_with_legacy_value_is_accepted_and_recorded(tmp_path) -> None:
    explicit = _tiny(1.5)
    config_path, checkpoint = _write_case(tmp_path, explicit, _without(explicit, "copy_operator_scalar"), "accepted")
    _, provenance = load_stage3_model(config_path, checkpoint, "cpu")
    assert provenance["embedded_config_defaulted_keys"] == ["copy_operator_scalar"]
    assert provenance["resolved_config"]["copy_operator_scalar"] == 1.5


def test_missing_legacy_field_with_a_different_explicit_value_is_refused(tmp_path) -> None:
    explicit = _tiny(0.5)
    config_path, checkpoint = _write_case(tmp_path, explicit, _without(explicit, "copy_operator_scalar"), "scalar-differs")
    with pytest.raises(ValueError, match=r"different architecture than the explicit config: \['copy_operator_scalar'\]"):
        load_stage3_model(config_path, checkpoint, "cpu")


def test_missing_field_not_on_the_allowlist_is_refused(tmp_path) -> None:
    explicit = _tiny(1.5)
    config_path, checkpoint = _write_case(tmp_path, explicit, _without(explicit, "qat"), "missing-qat")
    with pytest.raises(ValueError, match=r"different architecture than the explicit config: \['qat'\]"):
        load_stage3_model(config_path, checkpoint, "cpu")


def test_present_differing_field_is_refused_even_with_a_legacy_missing_field(tmp_path) -> None:
    explicit = _tiny(1.5)
    embedded = dict(_without(explicit, "copy_operator_scalar"), width=32)
    config_path, checkpoint = _write_case(tmp_path, explicit, embedded, "width-differs")
    with pytest.raises(ValueError, match=r"different architecture than the explicit config: \['width'\]"):
        load_stage3_model(config_path, checkpoint, "cpu")
