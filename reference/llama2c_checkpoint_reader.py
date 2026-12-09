"""Read a llama2.c version-0 float32 checkpoint (.bin) and its tokenizer (tok*.bin).

Layout verified against third_party/llama2.c/run.c memory_map_weights (lines 111-140),
read_checkpoint (142-161) and build_tokenizer.
"""
import struct
from dataclasses import dataclass

import numpy as np


@dataclass
class Llama2cConfig:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    classifier_weights_are_shared_with_embedding: bool

    @property
    def head_size(self):
        return self.dim // self.n_heads

    @property
    def kv_dim(self):
        return self.dim * self.n_kv_heads // self.n_heads


def read_llama2c_checkpoint(checkpoint_path):
    with open(checkpoint_path, "rb") as checkpoint_file:
        raw_bytes = checkpoint_file.read()
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, signed_vocab_size, seq_len = struct.unpack_from("<7i", raw_bytes, 0)
    config = Llama2cConfig(dim, hidden_dim, n_layers, n_heads, n_kv_heads, abs(signed_vocab_size), seq_len,
                           classifier_weights_are_shared_with_embedding=signed_vocab_size > 0)
    all_floats = np.frombuffer(raw_bytes, dtype="<f4", offset=28)
    cursor = 0

    def take(*shape):
        nonlocal cursor
        element_count = int(np.prod(shape))
        if cursor + element_count > all_floats.size:
            raise ValueError("checkpoint is shorter than its header claims")
        array = all_floats[cursor:cursor + element_count].reshape(shape).copy()
        cursor += element_count
        return array

    h, kv = config.head_size, config.kv_dim
    tensors = {
        "token_embedding_table": take(config.vocab_size, dim),
        "rms_att_weight": take(n_layers, dim),
        "wq": take(n_layers, dim, n_heads * h),
        "wk": take(n_layers, kv, dim),
        "wv": take(n_layers, kv, dim),
        "wo": take(n_layers, dim, n_heads * h),
        "rms_ffn_weight": take(n_layers, dim),
        "w1": take(n_layers, hidden_dim, dim),
        "w2": take(n_layers, dim, hidden_dim),
        "w3": take(n_layers, hidden_dim, dim),
        "rms_final_weight": take(dim),
    }
    take(seq_len * h // 2)  # legacy freq_cis_real, skipped like run.c
    take(seq_len * h // 2)  # legacy freq_cis_imag
    if config.classifier_weights_are_shared_with_embedding:
        tensors["wcls"] = tensors["token_embedding_table"]
    else:
        tensors["wcls"] = take(config.vocab_size, dim)
    if cursor != all_floats.size:
        raise ValueError(f"{all_floats.size - cursor} unexpected trailing floats in checkpoint")
    return config, tensors


def read_llama2c_tokenizer(tokenizer_path, vocab_size):
    with open(tokenizer_path, "rb") as tokenizer_file:
        raw_bytes = tokenizer_file.read()
    (max_token_length,) = struct.unpack_from("<i", raw_bytes, 0)
    cursor = 4
    token_byte_strings, token_scores = [], []
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fi", raw_bytes, cursor)
        cursor += 8
        token_byte_strings.append(raw_bytes[cursor:cursor + length])
        token_scores.append(score)
        cursor += length
    if cursor != len(raw_bytes):
        raise ValueError("tokenizer file has trailing bytes")
    return max_token_length, token_byte_strings, token_scores


def decode_token_ids_to_text(token_ids, token_byte_strings, beginning_of_sequence_id=1):
    """Same rules as run.c decode(): strip one leading space after BOS, expand <0xXX> byte tokens."""
    output = bytearray()
    previous_token = beginning_of_sequence_id
    for token in token_ids:
        piece = token_byte_strings[token]
        if previous_token == beginning_of_sequence_id and piece.startswith(b" "):
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            piece = bytes([int(piece[3:5], 16)])
        output += piece
        previous_token = token
    return output.decode("utf-8", errors="replace")
