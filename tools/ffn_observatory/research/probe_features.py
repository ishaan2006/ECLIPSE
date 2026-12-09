"""R18 probe adapter: extract declared development representations, derive labels, hash the dataset, run learning curves [host].

What this module does, in order:
1. Reads probe rows only through `split_access.read_split_rows`. The only split a probe may be fit on is `training`,
   read with the `data_diagnostics` principal. Probe, selection and final_eval reads are denied by the guard and the
   denial is logged. Rows carry token IDs, a query position, a template family, a sample ID and the raw label fields.
2. Checks that the requested feature site (stage, layer, position rule) is declared by the representation adapter.
   A site the adapter does not declare raises `UnsupportedProbeSiteError`. There is no fallback to zeros.
3. Derives labels from declared rules (`row_field`, `digits_remaining_in_expression_run`). A missing field raises;
   it is never read as 0.
4. Extracts one feature vector per row through the adapter (for the Stage 3 model, the existing residual-input capture
   in `student_attention_capture.run_student_once_and_capture`).
5. Hashes rows, features, labels, families, split roles and the site, so any data change changes the dataset hash.
6. Runs `linear_probe.run_linear_probe_with_controls` (held-out families, development-only regularization choice,
   shuffled-label control) and a learning curve over development-row fractions with the same held-out rows.

The output is a `[host]` document. Nothing here reads a protected or frozen-probe split, and no test uses real eval rows.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.ffn_observatory.research.linear_probe import run_linear_probe_with_controls
from tools.ffn_observatory.research.split_access import SplitPolicy, read_split_rows

PROBE_FEATURES_VERSION = "r18-probe-features-v1"
MEASUREMENT_LABEL = "[host]"
PROBE_FIT_SPLIT = "training"
PROBE_FIT_PRINCIPAL = "data_diagnostics"
PROBE_FIT_PURPOSE = "linear_probe_development"
DEFAULT_LEARNING_CURVE_FRACTIONS = (0.25, 0.5, 1.0)

STAGE_RESIDUAL_INPUT_BEFORE_LAYER = "residual_input_before_layer"
POSITION_RULE_ROW_QUERY_POSITION = "row_query_position"
POSITION_RULE_LAST_TOKEN = "last_token"
KNOWN_STAGES = (STAGE_RESIDUAL_INPUT_BEFORE_LAYER, "attention_probabilities")
KNOWN_POSITION_RULES = (POSITION_RULE_ROW_QUERY_POSITION, POSITION_RULE_LAST_TOKEN)
LABEL_RULE_ROW_FIELD = "row_field"
LABEL_RULE_DIGITS_REMAINING = "digits_remaining_in_expression_run"
KNOWN_LABEL_RULES = (LABEL_RULE_ROW_FIELD, LABEL_RULE_DIGITS_REMAINING)
_REQUIRED_ROW_KEYS = ("sample_id", "token_ids", "query_position", "template_family")


class UnsupportedProbeSiteError(ValueError):
    """The requested feature site is not declared by the adapter, or does not match a stored manifest."""


@dataclass(frozen=True)
class ProbeSite:
    stage: str
    layer_index: int
    position_rule: str

    def __post_init__(self) -> None:
        if self.stage not in KNOWN_STAGES:
            raise ValueError(f"unknown probe stage {self.stage!r}; known: {KNOWN_STAGES}")
        if self.position_rule not in KNOWN_POSITION_RULES:
            raise ValueError(f"unknown position rule {self.position_rule!r}; known: {KNOWN_POSITION_RULES}")
        if isinstance(self.layer_index, bool) or not isinstance(self.layer_index, int) or self.layer_index < 0:
            raise ValueError(f"layer_index must be a non-negative integer, got {self.layer_index!r}")

    def to_document(self) -> dict:
        return {"stage": self.stage, "layer_index": self.layer_index, "position_rule": self.position_rule}


@dataclass(frozen=True)
class ProbeLabelDerivation:
    rule: str
    field_name: str | None = None

    def __post_init__(self) -> None:
        if self.rule not in KNOWN_LABEL_RULES:
            raise ValueError(f"unknown label rule {self.rule!r}; known: {KNOWN_LABEL_RULES}")
        if self.rule == LABEL_RULE_ROW_FIELD and not self.field_name:
            raise ValueError("row_field label rule needs a field_name")

    def to_document(self) -> dict:
        return {"rule": self.rule, "field_name": self.field_name}

    def derive_labels(self, rows: Sequence[dict]) -> np.ndarray:
        labels = []
        for row_number, row in enumerate(rows):
            if self.rule == LABEL_RULE_ROW_FIELD:
                value = _required_integer(row, self.field_name, row_number)
            else:
                digit_index = _required_integer(row, "digit_index", row_number)
                run_digit_count = _required_integer(row, "run_digit_count", row_number)
                if not 0 <= digit_index < run_digit_count:
                    raise ValueError(f"row {row_number}: digit_index {digit_index} outside run of {run_digit_count}")
                value = run_digit_count - digit_index - 1
            if value < 0:
                raise ValueError(f"row {row_number}: derived label {value} is negative")
            labels.append(value)
        return np.asarray(labels, dtype=np.int64)


def _required_integer(row: dict, key: str | None, row_number: int) -> int:
    if key not in row:
        raise ValueError(f"row {row_number}: required label field {key!r} is missing (not treated as 0)")
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"row {row_number}: field {key!r} must be an integer, got {value!r}")
    return value


def check_site_supported(site: ProbeSite, capabilities: dict) -> None:
    """Raise UnsupportedProbeSiteError unless the adapter declares this stage, layer and position rule."""
    declared_stages = capabilities.get("stages", {})
    if site.stage not in declared_stages:
        raise UnsupportedProbeSiteError(f"adapter does not declare stage {site.stage!r} (missing capability)")
    stage_declaration = declared_stages[site.stage]
    if site.layer_index not in stage_declaration.get("layers", ()):
        raise UnsupportedProbeSiteError(
            f"layer {site.layer_index} is not declared for stage {site.stage!r}; declared {stage_declaration.get('layers')}"
        )
    if site.position_rule not in stage_declaration.get("position_rules", ()):
        raise UnsupportedProbeSiteError(
            f"position rule {site.position_rule!r} is not declared for stage {site.stage!r}"
        )


def check_site_matches_manifest(requested: ProbeSite, manifest_site: dict) -> None:
    """Raise when stored features were extracted at a different site than the one requested now."""
    if requested.to_document() != manifest_site:
        raise UnsupportedProbeSiteError(
            f"site mismatch: requested {requested.to_document()} but features were extracted at {manifest_site}"
        )


class Stage3ResidualAdapter:
    """Declares residual-input sites of a Stage 3 model and captures them with the existing read-only capture."""

    def __init__(self, model) -> None:
        self._model = model

    def declared_capabilities(self) -> dict:
        """Residual inputs are declared only when the model has an attention layer, because the existing capture
        needs one to run. Attention probabilities are not declared: this adapter does not extract them."""
        from train.stage3_model import SequenceCausalAttentionLayer

        if not any(isinstance(mixer, SequenceCausalAttentionLayer) for mixer in self._model.sequence_mixers):
            return {"adapter": "stage3-residual", "stages": {}}
        layer_count = len(self._model.sequence_mixers)
        return {
            "adapter": "stage3-residual",
            "stages": {
                STAGE_RESIDUAL_INPUT_BEFORE_LAYER: {
                    "layers": list(range(layer_count)),
                    "position_rules": [POSITION_RULE_ROW_QUERY_POSITION, POSITION_RULE_LAST_TOKEN],
                }
            },
        }

    def residual_inputs(self, token_ids: Sequence[int]) -> list[np.ndarray]:
        from tools.ffn_observatory.research.student_attention_capture import run_student_once_and_capture
        from train.stage3_model import SequenceCausalAttentionLayer

        attention_layer_index = next(
            index for index, mixer in enumerate(self._model.sequence_mixers)
            if isinstance(mixer, SequenceCausalAttentionLayer)
        )
        residual_inputs, _ = run_student_once_and_capture(self._model, list(token_ids), attention_layer_index)
        return residual_inputs


def validate_probe_row(row: dict, row_number: int) -> None:
    for key in _REQUIRED_ROW_KEYS:
        if key not in row:
            raise ValueError(f"row {row_number}: missing required key {key!r}")
    token_ids = row["token_ids"]
    if not isinstance(token_ids, list) or not token_ids or not all(
        isinstance(token, int) and not isinstance(token, bool) and token >= 0 for token in token_ids
    ):
        raise ValueError(f"row {row_number}: token_ids must be a non-empty list of non-negative integers")
    query_position = row["query_position"]
    if isinstance(query_position, bool) or not isinstance(query_position, int) or not 0 <= query_position < len(token_ids):
        raise ValueError(f"row {row_number}: query_position {query_position!r} is outside the {len(token_ids)} tokens")
    if not isinstance(row["template_family"], str) or not isinstance(row["sample_id"], str):
        raise TypeError(f"row {row_number}: sample_id and template_family must be strings")


def load_probe_rows(split: str, *, registry: dict, log_path: Path, policy: SplitPolicy | None = None,
                    candidate_id: str | None = None, split_hash: str | None = None) -> list[dict]:
    """Read probe rows through the split guard. Only `training` is readable with the probe-fitting principal; any other
    split raises SplitAccessDenied, and the attempt is logged by the guard."""
    rows = read_split_rows(split, principal=PROBE_FIT_PRINCIPAL, purpose=PROBE_FIT_PURPOSE, registry=registry,
                           log_path=Path(log_path), policy=policy, candidate_id=candidate_id, split_hash=split_hash,
                           output_scope="rows")
    for row_number, row in enumerate(rows):
        validate_probe_row(row, row_number)
    return rows


def _canonical_sha256(document) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def extract_probe_features(adapter, rows: Sequence[dict], site: ProbeSite) -> np.ndarray:
    """One feature vector per row, from the declared site. Raises if the adapter does not declare the site."""
    check_site_supported(site, adapter.declared_capabilities())
    if site.stage != STAGE_RESIDUAL_INPUT_BEFORE_LAYER:
        raise UnsupportedProbeSiteError(f"stage {site.stage!r} is declared but not extractable by this adapter")
    cache: dict[tuple[int, ...], list[np.ndarray]] = {}
    vectors = []
    for row_number, row in enumerate(rows):
        validate_probe_row(row, row_number)
        key = tuple(row["token_ids"])
        if key not in cache:
            cache[key] = adapter.residual_inputs(row["token_ids"])
        layer_states = cache[key]
        if site.layer_index >= len(layer_states):
            raise UnsupportedProbeSiteError(f"adapter returned {len(layer_states)} layers, need {site.layer_index}")
        state = np.asarray(layer_states[site.layer_index], dtype=np.float64)
        if state.ndim != 2 or state.shape[0] != len(row["token_ids"]):
            raise ValueError(f"row {row_number}: captured state has shape {state.shape}, expected [tokens, width]")
        if site.position_rule == POSITION_RULE_LAST_TOKEN:
            position = state.shape[0] - 1
        else:
            position = row["query_position"]
        vector = state[position]
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"row {row_number}: captured features are not finite")
        vectors.append(vector)
    return np.stack(vectors)


def hash_probe_dataset(*, rows: Sequence[dict], features: np.ndarray, labels: np.ndarray, families: np.ndarray,
                       split_roles: Sequence[str], site: ProbeSite, label_derivation: ProbeLabelDerivation) -> dict:
    """Hashes for every input of the probe. Changing any row, feature, label, family, split role, site or label rule
    changes `dataset_sha256`."""
    feature_bytes = np.ascontiguousarray(features, dtype="<f8")
    hashes = {
        "row_content_sha256": _canonical_sha256(rows),
        "feature_sha256": hashlib.sha256(
            json.dumps(list(feature_bytes.shape)).encode() + feature_bytes.tobytes()
        ).hexdigest(),
        "label_sha256": hashlib.sha256(np.ascontiguousarray(labels, dtype="<i8").tobytes()).hexdigest(),
        "family_sha256": _canonical_sha256([str(family) for family in families]),
        "split_role_sha256": _canonical_sha256(list(split_roles)),
        "site_sha256": _canonical_sha256(site.to_document()),
        "label_derivation_sha256": _canonical_sha256(label_derivation.to_document()),
    }
    hashes["dataset_sha256"] = _canonical_sha256(hashes)
    hashes["row_count"] = len(rows)
    hashes["family_count"] = len(np.unique(families))
    hashes["feature_dimension"] = int(features.shape[1])
    return hashes


def learning_curve(features: np.ndarray, labels: np.ndarray, families: Sequence[str], *, seed: int,
                   fractions: Sequence[float] = DEFAULT_LEARNING_CURVE_FRACTIONS,
                   number_of_held_out_families: int = 2) -> list[dict]:
    """Held-out accuracy, shuffled-label control and their gap at several development-row fractions. The held-out
    families and rows are the same at every point."""
    if not fractions:
        raise ValueError("fractions must not be empty")
    points = []
    for fraction in fractions:
        report = run_linear_probe_with_controls(features, labels, families, seed=seed,
                                                number_of_held_out_families=number_of_held_out_families,
                                                development_row_fraction=float(fraction))
        points.append({
            "development_row_fraction": float(fraction),
            "development_rows": report["development_rows"],
            "held_out_rows": report["held_out_rows"],
            "held_out_families": report["held_out_families"],
            "held_out_accuracy": report["held_out_accuracy"],
            "shuffled_label_control_accuracy": report["shuffled_label_control_accuracy"],
            "gap_over_control": report["held_out_accuracy"] - report["shuffled_label_control_accuracy"],
            "selected_regularization": report["selected_regularization"],
        })
    return points


def control_not_above_chance_by_two_standard_errors(report: dict) -> bool:
    """One-sided gate: True when the shuffled-label control does not exceed chance by more than 2 binomial SE (p = chance,
    n = held-out rows). A control BELOW chance also passes, because it carries no signal. This is a single shuffle draw:
    on cluster-structured features one draw can sit well below chance, so this flag is evidence only together with the
    real-minus-control gap in the learning curve."""
    chance = report["chance_accuracy"]
    standard_error = math.sqrt(chance * (1.0 - chance) / report["held_out_rows"])
    return report["shuffled_label_control_accuracy"] <= chance + 2.0 * standard_error


def build_probe_report(*, rows: Sequence[dict], features: np.ndarray, site: ProbeSite,
                       label_derivation: ProbeLabelDerivation, split: str, seed: int,
                       fractions: Sequence[float] = DEFAULT_LEARNING_CURVE_FRACTIONS,
                       number_of_held_out_families: int = 2) -> dict:
    """Probe report for rows whose features were already extracted at `site`. Every number is [host]."""
    if split != PROBE_FIT_SPLIT:
        raise ValueError(f"probes may only be fit on the {PROBE_FIT_SPLIT!r} split, got {split!r}")
    if features.shape[0] != len(rows):
        raise ValueError(f"{features.shape[0]} feature rows for {len(rows)} probe rows")
    labels = label_derivation.derive_labels(rows)
    families = np.asarray([row["template_family"] for row in rows])
    split_roles = [split] * len(rows)
    hashes = hash_probe_dataset(rows=rows, features=features, labels=labels, families=families,
                                split_roles=split_roles, site=site, label_derivation=label_derivation)
    report = run_linear_probe_with_controls(features, labels, families, seed=seed,
                                            number_of_held_out_families=number_of_held_out_families)
    report["control_not_above_chance_by_two_standard_errors"] = control_not_above_chance_by_two_standard_errors(report)
    report["margin_over_control"] = report["held_out_accuracy"] - report["shuffled_label_control_accuracy"]
    return {
        "version": PROBE_FEATURES_VERSION,
        "measurement_label": MEASUREMENT_LABEL,
        "site": site.to_document(),
        "label_derivation": label_derivation.to_document(),
        "split": split,
        "split_role_principal": PROBE_FIT_PRINCIPAL,
        "protected_split_used": False,
        "seed": seed,
        "dataset_hashes": hashes,
        "probe": report,
        "learning_curve": learning_curve(features, labels, families, seed=seed, fractions=fractions,
                                         number_of_held_out_families=number_of_held_out_families),
    }
