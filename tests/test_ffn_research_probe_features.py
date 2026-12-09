"""R18 probe adapter acceptance tests: declared sites, label derivation, split-guard refusals, dataset hashes, learning
curves, and a planted-signal recovery check. Synthetic fixtures only; no real checkpoint, no eval or probe split [host]."""

from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import pytest

from tools.ffn_observatory.research import probe_features as pf
from tools.ffn_observatory.research.linear_probe import run_linear_probe_with_controls
from tools.ffn_observatory.research.split_access import SplitAccessDenied

CLASSES = 4
WIDTH = 12
FAMILIES = 8
ROWS_PER_FAMILY = 60


class ToyResidualAdapter:
    """Two layers of residual inputs. Layer 0 is noise. Layer 1 carries a planted linear code of the query token:
    the query token is 10 + label, and its embedding is the planted signal at layer 1 (plus tiny noise)."""

    def __init__(self, layer_count: int = 2, declared_position_rules=("row_query_position", "last_token")):
        self.layer_count = layer_count
        self.declared_position_rules = tuple(declared_position_rules)
        table_rng = np.random.default_rng(12345)
        self.token_embedding = table_rng.normal(size=(64, WIDTH))
        self.calls = 0

    def declared_capabilities(self) -> dict:
        return {"adapter": "toy", "stages": {"residual_input_before_layer": {
            "layers": list(range(self.layer_count)), "position_rules": list(self.declared_position_rules)}}}

    def residual_inputs(self, token_ids):
        self.calls += 1
        tokens = np.asarray(token_ids)
        noise_rng = np.random.default_rng(int(tokens.sum()) * 7 + len(tokens))
        states = []
        for layer_index in range(self.layer_count):
            if layer_index == 1:
                state = self.token_embedding[tokens] + 0.01 * noise_rng.normal(size=(len(tokens), WIDTH))
            else:
                state = noise_rng.normal(size=(len(tokens), WIDTH))
            states.append(state)
        return states


def _planted_rows(seed: int, *, families: int = FAMILIES, rows_per_family: int = ROWS_PER_FAMILY):
    """Rows whose query token (position 2) encodes the label as token 10 + label. The label is not the family."""
    rng = np.random.default_rng(seed)
    rows = []
    for family_index in range(families):
        for row_index in range(rows_per_family):
            label = int(rng.integers(0, CLASSES))
            rows.append({
                "sample_id": f"s{family_index}-{row_index}",
                "token_ids": [1, 2 + family_index, 10 + label],
                "query_position": 2,
                "template_family": f"family_{family_index}",
                "label_value": label,
            })
    return rows


def _random_label_rows(seed: int):
    """Labels independent of the adapter's features: the token at the query position is random noise per row."""
    rng = np.random.default_rng(seed)
    rows = []
    for family_index in range(FAMILIES):
        for row_index in range(ROWS_PER_FAMILY):
            rows.append({
                "sample_id": f"r{family_index}-{row_index}",
                "token_ids": [1, 2, int(rng.integers(10, 60))],
                "query_position": 2,
                "template_family": f"family_{family_index}",
                "label_value": int(rng.integers(0, CLASSES)),
            })
    return rows


LABEL_FIELD = pf.ProbeLabelDerivation(rule="row_field", field_name="label_value")
LAYER_ONE_SITE = pf.ProbeSite(stage="residual_input_before_layer", layer_index=1, position_rule="row_query_position")


def test_planted_linear_signal_is_recovered_and_shuffled_control_is_not() -> None:
    rows = _planted_rows(seed=0)
    adapter = ToyResidualAdapter()
    features = pf.extract_probe_features(adapter, rows, LAYER_ONE_SITE)

    report = pf.build_probe_report(rows=rows, features=features, site=LAYER_ONE_SITE, label_derivation=LABEL_FIELD,
                                   split="training", seed=1, fractions=(1.0,))

    probe = report["probe"]
    assert probe["held_out_rows"] == 2 * ROWS_PER_FAMILY
    assert probe["held_out_accuracy"] >= 0.95
    # One-sided gate: the control must not sit above chance (1/4) by more than 2 SE of 120 held-out rows (about 0.079).
    # The single shuffle draw here lands BELOW chance (0.0), because the planted features are four tight clusters and
    # the shuffled probe maps each cluster to a wrong class. That is still "no signal", so it passes the one-sided gate.
    assert probe["shuffled_label_control_accuracy"] <= 0.25 + 2 * math.sqrt(0.25 * 0.75 / 120)
    assert probe["control_not_above_chance_by_two_standard_errors"] is True
    assert probe["held_out_accuracy"] - probe["shuffled_label_control_accuracy"] > 0.6


def test_site_on_layer_without_planted_signal_does_not_recover_the_label() -> None:
    rows = _planted_rows(seed=0)
    adapter = ToyResidualAdapter()
    layer_zero_site = pf.ProbeSite(stage="residual_input_before_layer", layer_index=0, position_rule="row_query_position")
    features = pf.extract_probe_features(adapter, rows, layer_zero_site)
    labels = LABEL_FIELD.derive_labels(rows)
    families = np.asarray([row["template_family"] for row in rows])

    report = run_linear_probe_with_controls(features, labels, families, seed=1)

    assert report["held_out_accuracy"] < 0.5  # noise layer: far below the planted 0.95


def test_site_outside_declared_layers_is_an_explicit_unsupported_error() -> None:
    rows = _planted_rows(seed=0, families=3, rows_per_family=4)
    with pytest.raises(pf.UnsupportedProbeSiteError, match="layer 9 is not declared"):
        pf.extract_probe_features(ToyResidualAdapter(), rows,
                                  pf.ProbeSite(stage="residual_input_before_layer", layer_index=9,
                                               position_rule="row_query_position"))


def test_undeclared_stage_and_undeclared_position_rule_are_missing_capabilities() -> None:
    rows = _planted_rows(seed=0, families=3, rows_per_family=4)
    attention_site = pf.ProbeSite(stage="attention_probabilities", layer_index=1, position_rule="row_query_position")
    with pytest.raises(pf.UnsupportedProbeSiteError, match="missing capability"):
        pf.extract_probe_features(ToyResidualAdapter(), rows, attention_site)

    query_only_adapter = ToyResidualAdapter(declared_position_rules=("row_query_position",))
    last_token_site = pf.ProbeSite(stage="residual_input_before_layer", layer_index=1, position_rule="last_token")
    with pytest.raises(pf.UnsupportedProbeSiteError, match="last_token"):
        pf.extract_probe_features(query_only_adapter, rows, last_token_site)


def test_declared_but_unextractable_stage_is_refused_not_silently_replaced_by_residuals() -> None:
    class DeclaresAttentionOnly(ToyResidualAdapter):
        def declared_capabilities(self):
            return {"adapter": "toy", "stages": {"attention_probabilities": {"layers": [1],
                                                                             "position_rules": ["row_query_position"]}}}

    rows = _planted_rows(seed=0, families=3, rows_per_family=4)
    site = pf.ProbeSite(stage="attention_probabilities", layer_index=1, position_rule="row_query_position")
    with pytest.raises(pf.UnsupportedProbeSiteError, match="declared but not extractable"):
        pf.extract_probe_features(DeclaresAttentionOnly(), rows, site)


def test_site_mismatch_with_stored_manifest_fails_and_exact_match_passes() -> None:
    stored = LAYER_ONE_SITE.to_document()
    pf.check_site_matches_manifest(LAYER_ONE_SITE, stored)
    other_layer = pf.ProbeSite(stage="residual_input_before_layer", layer_index=0, position_rule="row_query_position")
    with pytest.raises(pf.UnsupportedProbeSiteError, match="site mismatch"):
        pf.check_site_matches_manifest(other_layer, stored)


def test_invalid_site_declarations_fail_fast() -> None:
    with pytest.raises(ValueError, match="unknown probe stage"):
        pf.ProbeSite(stage="gate_activations", layer_index=0, position_rule="last_token")
    with pytest.raises(ValueError, match="unknown position rule"):
        pf.ProbeSite(stage="residual_input_before_layer", layer_index=0, position_rule="middle")
    with pytest.raises(ValueError, match="layer_index"):
        pf.ProbeSite(stage="residual_input_before_layer", layer_index=True, position_rule="last_token")


def test_missing_label_field_is_an_error_and_is_never_read_as_zero() -> None:
    rows = _planted_rows(seed=0, families=3, rows_per_family=4)
    for row in rows:
        del row["label_value"]
    with pytest.raises(ValueError, match="is missing"):
        LABEL_FIELD.derive_labels(rows)


def test_digits_remaining_label_matches_hand_computed_values() -> None:
    rule = pf.ProbeLabelDerivation(rule="digits_remaining_in_expression_run")
    rows = [
        {"digit_index": 0, "run_digit_count": 3},  # 3 digits, first one: 2 remain after it
        {"digit_index": 2, "run_digit_count": 3},  # last digit: 0 remain (a real zero, not missing)
        {"digit_index": 1, "run_digit_count": 4},  # 2 remain
    ]
    assert rule.derive_labels(rows).tolist() == [2, 0, 2]
    with pytest.raises(ValueError, match="outside run"):
        rule.derive_labels([{"digit_index": 3, "run_digit_count": 3}])
    with pytest.raises(TypeError, match="must be an integer"):
        LABEL_FIELD.derive_labels([{"label_value": 1.0}])


def test_dataset_hashes_change_with_any_input_and_ignore_key_order() -> None:
    rows = _planted_rows(seed=3, families=3, rows_per_family=5)
    adapter = ToyResidualAdapter()
    features = pf.extract_probe_features(adapter, rows, LAYER_ONE_SITE)
    labels = LABEL_FIELD.derive_labels(rows)
    families = np.asarray([row["template_family"] for row in rows])
    roles = ["training"] * len(rows)

    def hashes(rows_=rows, features_=features, labels_=labels, families_=families, roles_=roles, site=LAYER_ONE_SITE):
        return pf.hash_probe_dataset(rows=rows_, features=features_, labels=labels_, families=families_,
                                     split_roles=roles_, site=site, label_derivation=LABEL_FIELD)

    base = hashes()
    assert hashes() == base  # deterministic
    reordered_rows = [dict(reversed(list(row.items()))) for row in rows]
    assert hashes(rows_=reordered_rows)["dataset_sha256"] == base["dataset_sha256"]  # key order is not data

    changed_label = labels.copy()
    changed_label[0] = (changed_label[0] + 1) % CLASSES
    assert hashes(labels_=changed_label)["label_sha256"] != base["label_sha256"]
    assert hashes(labels_=changed_label)["dataset_sha256"] != base["dataset_sha256"]

    nudged_features = features.copy()
    nudged_features[0, 0] += 1e-9
    assert hashes(features_=nudged_features)["feature_sha256"] != base["feature_sha256"]

    renamed_families = families.copy()
    renamed_families[-1] = "family_renamed"
    assert hashes(families_=renamed_families)["family_sha256"] != base["family_sha256"]

    changed_rows = copy.deepcopy(rows)
    changed_rows[4]["token_ids"][0] = 9
    assert hashes(rows_=changed_rows)["row_content_sha256"] != base["row_content_sha256"]

    other_site = pf.ProbeSite(stage="residual_input_before_layer", layer_index=0, position_rule="row_query_position")
    assert hashes(site=other_site)["site_sha256"] != base["site_sha256"]
    assert base["row_count"] == 15 and base["family_count"] == 3 and base["feature_dimension"] == WIDTH


def test_probe_rows_are_read_only_through_the_split_guard_and_denials_are_logged(tmp_path) -> None:
    training_path = tmp_path / "training.jsonl"
    probe_path = tmp_path / "probe.jsonl"
    final_path = tmp_path / "final.jsonl"
    selection_path = tmp_path / "selection.jsonl"
    training_row = {"sample_id": "t0", "token_ids": [1, 12], "query_position": 1, "template_family": "f0",
                    "label_value": 2}
    training_path.write_text(json.dumps(training_row) + "\n", encoding="utf-8")
    for path in (probe_path, final_path, selection_path):
        path.write_text(json.dumps({"sample_id": "x", "token_ids": [1], "query_position": 0,
                                    "template_family": "f", "label_value": 0}) + "\n", encoding="utf-8")
    registry = {name: {"path": path, "status": "frozen", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for name, path in (("training", training_path), ("probe", probe_path),
                                   ("final_eval", final_path), ("selection", selection_path))}
    log = tmp_path / "access.log"

    rows = pf.load_probe_rows("training", registry=registry, log_path=log)
    assert rows == [training_row]

    for refused in ("probe", "final_eval", "selection"):
        with pytest.raises(SplitAccessDenied):
            pf.load_probe_rows(refused, registry=registry, log_path=log)

    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(event["split"], event["decision"]) for event in events] == [
        ("training", "allowed"), ("probe", "denied"), ("final_eval", "denied"), ("selection", "denied")]
    assert all(event["principal"] == "data_diagnostics" for event in events)


def test_probe_fit_refuses_non_training_split_names_and_malformed_rows(tmp_path) -> None:
    rows = _planted_rows(seed=0, families=3, rows_per_family=4)
    features = pf.extract_probe_features(ToyResidualAdapter(), rows, LAYER_ONE_SITE)
    for split in ("probe", "selection", "final_eval"):
        with pytest.raises(ValueError, match="may only be fit on"):
            pf.build_probe_report(rows=rows, features=features, site=LAYER_ONE_SITE, label_derivation=LABEL_FIELD,
                                  split=split, seed=0)

    training_file = tmp_path / "bad.jsonl"
    training_file.write_text(json.dumps({"sample_id": "b", "token_ids": [1, 2], "query_position": 5,
                                         "template_family": "f", "label_value": 0}) + "\n", encoding="utf-8")
    registry = {"training": {"path": training_file, "status": "frozen", "sha256": "unused"}}
    with pytest.raises(ValueError, match="query_position"):
        pf.load_probe_rows("training", registry=registry, log_path=tmp_path / "log.jsonl")


def test_learning_curve_keeps_held_out_rows_fixed_and_grows_development_rows() -> None:
    rows = _planted_rows(seed=0)
    features = pf.extract_probe_features(ToyResidualAdapter(), rows, LAYER_ONE_SITE)
    labels = LABEL_FIELD.derive_labels(rows)
    families = np.asarray([row["template_family"] for row in rows])

    curve = pf.learning_curve(features, labels, families, seed=4, fractions=(0.25, 0.5, 1.0))

    # Hand computed: 8 families, 2 held out, so 6 development families of 60 rows. Each development family keeps
    # round(fraction * 60) rows: 15, 30, 60. Totals: 6 * 15 = 90, 6 * 30 = 180, 6 * 60 = 360.
    assert [point["development_rows"] for point in curve] == [90, 180, 360]
    assert len({tuple(point["held_out_families"]) for point in curve}) == 1
    assert [point["held_out_rows"] for point in curve] == [2 * ROWS_PER_FAMILY] * 3
    assert curve[-1]["gap_over_control"] > 0.6


def test_learning_curve_rejects_fractions_outside_zero_one() -> None:
    rows = _planted_rows(seed=0, families=4, rows_per_family=6)
    features = pf.extract_probe_features(ToyResidualAdapter(), rows, LAYER_ONE_SITE)
    labels = LABEL_FIELD.derive_labels(rows)
    families = np.asarray([row["template_family"] for row in rows])
    for bad_fraction in (0.0, 1.5, -0.2):
        with pytest.raises(ValueError, match="development_row_fraction"):
            pf.learning_curve(features, labels, families, seed=0, fractions=(bad_fraction,))


def test_random_labels_show_no_held_out_signal_on_the_probe_pipeline() -> None:
    rows = _random_label_rows(seed=21)
    features = pf.extract_probe_features(ToyResidualAdapter(), rows, LAYER_ONE_SITE)

    report = pf.build_probe_report(rows=rows, features=features, site=LAYER_ONE_SITE, label_derivation=LABEL_FIELD,
                                   split="training", seed=2, fractions=(1.0,))

    probe = report["probe"]
    # The label is independent of the feature. Both the real probe and its control must sit near chance.
    assert abs(probe["held_out_accuracy"] - 0.25) <= 2 * math.sqrt(0.25 * 0.75 / probe["held_out_rows"]) + 0.05
    assert probe["control_not_above_chance_by_two_standard_errors"] is True


def test_build_report_is_deterministic_and_labels_every_number_as_host() -> None:
    rows = _planted_rows(seed=7, families=5, rows_per_family=12)
    features = pf.extract_probe_features(ToyResidualAdapter(), rows, LAYER_ONE_SITE)
    first = pf.build_probe_report(rows=rows, features=features, site=LAYER_ONE_SITE, label_derivation=LABEL_FIELD,
                                  split="training", seed=9, fractions=(0.5, 1.0))
    second = pf.build_probe_report(rows=rows, features=features, site=LAYER_ONE_SITE, label_derivation=LABEL_FIELD,
                                   split="training", seed=9, fractions=(0.5, 1.0))
    assert first == second
    assert first["measurement_label"] == "[host]" and first["probe"]["measurement_label"] == "[host]"
    assert first["protected_split_used"] is False
    assert first["site"] == LAYER_ONE_SITE.to_document()
    assert first["dataset_hashes"]["dataset_sha256"] != ""


@pytest.mark.parametrize("fraction", [0.0, 1.2])
def test_linear_probe_rejects_development_fraction_outside_zero_one(fraction: float) -> None:
    rows = _planted_rows(seed=0, families=4, rows_per_family=6)
    features = pf.extract_probe_features(ToyResidualAdapter(), rows, LAYER_ONE_SITE)
    labels = LABEL_FIELD.derive_labels(rows)
    families = [row["template_family"] for row in rows]
    with pytest.raises(ValueError, match="development_row_fraction"):
        run_linear_probe_with_controls(features, labels, families, seed=0, development_row_fraction=fraction)


def test_stage3_residual_adapter_on_a_tiny_random_model_declares_and_captures_only_declared_sites() -> None:
    torch = pytest.importorskip("torch")
    from train.stage3_model import Stage3Config, Stage3LanguageModel

    torch.manual_seed(0)
    config = Stage3Config(vocab_size=16, width=8, num_layers=2, layer_types=("mingru", "attn"), kv_dim=4,
                          expert_hidden=8, expert_count=2, top_k_mask=0, shared_anchor_units=0, qat=False,
                          max_seq_len=8)
    model = Stage3LanguageModel(config).eval()
    adapter = pf.Stage3ResidualAdapter(model)

    capabilities = adapter.declared_capabilities()
    assert capabilities["stages"]["residual_input_before_layer"]["layers"] == [0, 1]
    assert "attention_probabilities" not in capabilities["stages"]

    token_ids = [1, 4, 7, 2]
    states = adapter.residual_inputs(token_ids)
    assert len(states) == 2 and all(state.shape == (4, 8) for state in states)

    rows = [{"sample_id": "tiny", "token_ids": token_ids, "query_position": 2, "template_family": "tiny_family",
             "label_value": 0}]
    site = pf.ProbeSite(stage="residual_input_before_layer", layer_index=1, position_rule="row_query_position")
    features = pf.extract_probe_features(adapter, rows, site)
    assert features.shape == (1, 8)
    assert np.allclose(features[0], states[1][2])

    with pytest.raises(pf.UnsupportedProbeSiteError, match="layer 2 is not declared"):
        pf.extract_probe_features(adapter, rows, pf.ProbeSite(stage="residual_input_before_layer", layer_index=2,
                                                              position_rule="row_query_position"))


def test_mingru_only_model_declares_no_residual_site_so_extraction_fails_explicitly() -> None:
    torch = pytest.importorskip("torch")
    from train.stage3_model import Stage3Config, Stage3LanguageModel

    torch.manual_seed(0)
    config = Stage3Config(vocab_size=16, width=8, num_layers=1, layer_types=("mingru",), kv_dim=4, expert_hidden=8,
                          expert_count=2, top_k_mask=0, shared_anchor_units=0, qat=False, max_seq_len=8)
    adapter = pf.Stage3ResidualAdapter(Stage3LanguageModel(config).eval())
    assert adapter.declared_capabilities()["stages"] == {}
    rows = [{"sample_id": "m", "token_ids": [1, 2], "query_position": 0, "template_family": "f", "label_value": 0}]
    with pytest.raises(pf.UnsupportedProbeSiteError, match="missing capability"):
        pf.extract_probe_features(adapter, rows, pf.ProbeSite(stage="residual_input_before_layer", layer_index=0,
                                                              position_rule="row_query_position"))
