"""Read-only capture of residual inputs and attention probabilities from the Stage 3 student [host].

One forward pass under `no_grad` records the input of every sequence mixer, which is the residual stream before that
layer. The attention probabilities of the attention layer are then recomputed from its captured input, using the same
steps as `SequenceCausalAttentionLayer.forward`: q and k rounded to 1/64 when QAT is on, scaled dot product, causal
mask, softmax. Nothing is written to the model.

Output shape convention: probabilities are [heads, query, key] with heads = 1, the form `attention_view` expects.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from train.stage3_model import SequenceCausalAttentionLayer, Stage3LanguageModel

_QUANTIZATION_SCALE = 64.0


def attention_probabilities_from_layer_input(attention_layer: SequenceCausalAttentionLayer, layer_input: torch.Tensor) -> np.ndarray:
    """Causal softmax attention probabilities [1, T, T] for one [T, width] layer input. Same steps as the layer."""
    if layer_input.ndim != 2 or layer_input.shape[1] != attention_layer.width:
        raise ValueError(f"layer input must have shape [tokens, {attention_layer.width}], got {tuple(layer_input.shape)}")
    with torch.no_grad():
        query = attention_layer.q_proj(layer_input)
        key = attention_layer.k_proj(layer_input)
        if attention_layer.qat:
            query = torch.clamp(torch.round(query * _QUANTIZATION_SCALE), -128.0, 127.0) / _QUANTIZATION_SCALE
            key = torch.clamp(torch.round(key * _QUANTIZATION_SCALE), -128.0, 127.0) / _QUANTIZATION_SCALE
        token_count = layer_input.shape[0]
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(float(attention_layer.kv_dim))
        causal_mask = torch.triu(torch.ones(token_count, token_count, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
    return probabilities.numpy().astype(np.float64)[np.newaxis]


def run_student_once_and_capture(
    model: Stage3LanguageModel, token_ids: list[int], attention_layer_index: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """One forward pass. Returns (residual input of each layer as [tokens, width], attention probabilities [1, T, T])."""
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    if len(token_ids) > model.config.max_seq_len:
        raise ValueError(f"{len(token_ids)} tokens exceed max_seq_len {model.config.max_seq_len}")
    if not 0 <= attention_layer_index < len(model.sequence_mixers):
        raise ValueError(f"attention_layer_index {attention_layer_index} is outside the model")
    attention_layer = model.sequence_mixers[attention_layer_index]
    if not isinstance(attention_layer, SequenceCausalAttentionLayer):
        raise TypeError(f"layer {attention_layer_index} is not an attention layer")

    residual_inputs: dict[int, torch.Tensor] = {}

    def record_input(layer_index: int):
        def hook(module, inputs):
            residual_inputs[layer_index] = inputs[0].detach()[0].clone()

        return hook

    handles = [mixer.register_forward_pre_hook(record_input(index)) for index, mixer in enumerate(model.sequence_mixers)]
    try:
        with torch.no_grad():
            model(torch.tensor([token_ids], dtype=torch.long))
    finally:
        for handle in handles:
            handle.remove()

    probabilities = attention_probabilities_from_layer_input(attention_layer, residual_inputs[attention_layer_index])
    residuals = [residual_inputs[index].cpu().numpy().astype(np.float64) for index in range(len(model.sequence_mixers))]
    return residuals, probabilities
