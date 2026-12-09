"""Read-only load of the Stage 3 student, and weight composition for the F66 copy-head scorer (D2.2) [host].

The checkpoint is opened for reading only. Nothing is written to it, and no gradient is tracked. The effective weights
are the deployed INT8 codes divided by 2^shift, the same values the layer uses in its forward pass.

Composition for the attention layer at `attention_layer_index`:
- embedding E = token_embedding.weight, shape [vocab, width].
- OV circuit = o_proj @ v_proj, shape [width, width]. The attention layer has kv_dim = 64 and no head split, so this is
  one head and the output has one OV matrix.
- unembedding U[v] = class_head[v // 32] + token_head[v]. The class-factored head is linear, so this is exact.

Not in the composition, so a score cannot see them:
- the final RMSNorm, and the residual contributions of the other layers;
- the copy operator (`copy_gate`), which is a weight-free logit boost and not an attention path;
- the activation rounding of the q, k and v projections.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train.stage3_model import PowerOfTwoInt8Linear, SequenceCausalAttentionLayer, Stage3Config, Stage3LanguageModel

CLASS_FACTORED_TOKENS_PER_CLASS = 32


def load_student_read_only(checkpoint_path: str | Path, config_path: str | Path) -> Stage3LanguageModel:
    """Build the model from its config and load the saved state strictly. The checkpoint file is only read."""
    config_document = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if "config" not in config_document:
        raise ValueError(f"config file {config_path} has no 'config' object")
    config_fields = dict(config_document["config"])
    config_fields["layer_types"] = tuple(config_fields["layer_types"])
    model = Stage3LanguageModel(Stage3Config(**config_fields))
    saved = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        raise ValueError(f"checkpoint {checkpoint_path} has no 'model_state_dict'")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def effective_int8_weight(layer: PowerOfTwoInt8Linear) -> np.ndarray:
    """Weight as the layer computes with it: INT8 codes / 2^shift when QAT is on, otherwise the raw float weight."""
    with torch.no_grad():
        if not layer.qat:
            return layer.weight.detach().cpu().numpy().astype(np.float64)
        codes, shift = layer.quantized_int8_weight_and_shift()
        return codes.detach().cpu().numpy().astype(np.float64) / float(1 << shift)


def compose_copy_weights_for_scorer(model: Stage3LanguageModel, attention_layer_index: int) -> dict:
    """Matrices for `copy_head_scorer.score_copy_heads`. Returns arrays and the terms left out of the composition."""
    if not 0 <= attention_layer_index < len(model.sequence_mixers):
        raise ValueError(f"attention_layer_index {attention_layer_index} is outside 0..{len(model.sequence_mixers) - 1}")
    attention_layer = model.sequence_mixers[attention_layer_index]
    if not isinstance(attention_layer, SequenceCausalAttentionLayer):
        raise TypeError(f"layer {attention_layer_index} is not an attention layer")
    if model.class_head is None or model.token_head is None:
        raise ValueError("this composition needs the class-factored head (class_head and token_head)")

    value_weight = effective_int8_weight(attention_layer.v_proj)  # [kv_dim, width]
    output_weight = effective_int8_weight(attention_layer.o_proj)  # [width, kv_dim]
    ov_matrix = output_weight @ value_weight  # [width, width]
    class_weight = effective_int8_weight(model.class_head)  # [classes, width]
    token_weight = effective_int8_weight(model.token_head)  # [classes * 32, width]
    if token_weight.shape[0] != class_weight.shape[0] * CLASS_FACTORED_TOKENS_PER_CLASS:
        raise ValueError(
            f"class head has {class_weight.shape[0]} classes but token head has {token_weight.shape[0]} rows"
        )
    unembedding = np.repeat(class_weight, CLASS_FACTORED_TOKENS_PER_CLASS, axis=0) + token_weight
    with torch.no_grad():
        embedding = model.token_embedding.weight.detach().cpu().numpy().astype(np.float64)
    return {
        "embedding": embedding,
        "unembedding": unembedding,
        "ov_matrices": ov_matrix[np.newaxis],
        "head_count": 1,
        "excluded_terms": (
            "final_norm",
            "residual_contributions_of_other_layers",
            "copy_gate_logit_boost",
            "q_k_v_activation_rounding",
        ),
    }
