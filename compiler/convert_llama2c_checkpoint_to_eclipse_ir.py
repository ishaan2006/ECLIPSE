"""Convert a llama2.c checkpoint to ECLIPSE IR: <name>.eclipse.json + <name>.eclipse.bin (+ tokenizer blob)."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

from reference.integer_llama_reference import QuantizedLlama
from reference.llama2c_checkpoint_reader import read_llama2c_checkpoint, read_llama2c_tokenizer

FORMAT_VERSION = 1


class BlobWriter:
    def __init__(self):
        self.blob, self.tensor_records = bytearray(), []

    def add(self, tensor_name, array, dtype_name):
        while len(self.blob) % 4:
            self.blob.append(0)
        raw = np.ascontiguousarray(array).tobytes()
        self.tensor_records.append({"tensor_name": tensor_name, "dtype": dtype_name, "shape": list(array.shape),
                                    "blob_offset_bytes": len(self.blob), "blob_length_bytes": len(raw),
                                    "fixed_point_fractional_bits": 0})
        self.blob += raw


def convert(checkpoint_path, tokenizer_path, output_directory, model_name="stories260k"):
    config, float_tensors = read_llama2c_checkpoint(checkpoint_path)
    model = QuantizedLlama(config, float_tensors)
    writer = BlobWriter()
    for layer in range(config.n_layers):
        for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            int8_matrix, scale_q16 = model.matrices[name][layer]
            writer.add(f"layer{layer}.{name}.weights", int8_matrix, "int8")
            writer.add(f"layer{layer}.{name}.row_scale_q16", scale_q16.astype("<u4"), "uint32")
        writer.add(f"layer{layer}.rms_att_weight_q12", model.matrices["rms_att_weight"][layer].astype("<i2"), "int16")
        writer.add(f"layer{layer}.rms_ffn_weight_q12", model.matrices["rms_ffn_weight"][layer].astype("<i2"), "int16")
    embedding_int8, embedding_scale = model.embedding
    writer.add("embedding_and_classifier.weights", embedding_int8, "int8")
    writer.add("embedding_and_classifier.row_scale_q16", embedding_scale.astype("<u4"), "uint32")
    writer.add("rms_final_weight_q12", model.rms_final_q12.astype("<i2"), "int16")
    _, token_strings, _ = read_llama2c_tokenizer(tokenizer_path, config.vocab_size)
    tokenizer_blob = b"".join(struct.pack("B", len(s)) + s for s in token_strings)  # max token length < 256 (checked)
    if any(len(s) > 255 for s in token_strings):
        raise ValueError("token longer than 255 bytes")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / f"{model_name}.eclipse.bin").write_bytes(bytes(writer.blob))
    (output_directory / f"{model_name}.tokenizer.bin").write_bytes(tokenizer_blob)
    ir = {"format_version": FORMAT_VERSION, "model_name": model_name,
          "config": {k: getattr(config, k) for k in ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")},
          "tensors": writer.tensor_records}
    (output_directory / f"{model_name}.eclipse.json").write_text(json.dumps(ir, indent=1))
    return len(writer.blob), len(tokenizer_blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    weight_bytes, tokenizer_bytes = convert(arguments.checkpoint, arguments.tokenizer, arguments.out)
    print(f"weights {weight_bytes} bytes, tokenizer {tokenizer_bytes} bytes")
