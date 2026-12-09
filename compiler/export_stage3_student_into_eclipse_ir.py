"""Export the frozen Stage 3 INT8 student as JSON metadata and little-endian tensor bytes.

Checkpoint loading/float quantization happen only here, never in integer inference.
This separate Stage 3 exporter avoids changing the incompatible Stage 2 ternary format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reference.stage3_integer_student_reference import build_stage3_student_lookup_tables
from reference.validate_eclipse_ir import validate_eclipse_ir
from train.stage3_model import PowerOfTwoInt8Linear, Stage3Config, Stage3LanguageModel


def quantize_stage3_model(model: Stage3LanguageModel) -> dict:
    """Use the model's actual QAT codes/shifts; fail on unsupported architecture."""
    config = model.config
    if (config.width != 256 or config.vocab_size != 1024 or config.kv_dim != 64
            or config.expert_hidden != 256 or config.top_k_mask != 32
            or config.shared_anchor_units or config.per_layer_embeddings
            or not config.class_factored_head or not config.use_copy_operator or not config.qat):
        raise ValueError('unsupported Stage 3 configuration')
    weights = {'layer_types': list(config.layer_types), 'tables': build_stage3_student_lookup_tables()}

    def fixed(values, bits, low, high):
        scaled = torch.round(values.detach().cpu() * (1 << bits))
        if not torch.isfinite(scaled).all() or (scaled < low).any() or (scaled > high).any():
            raise ValueError('fixed-point tensor outside representable range')
        return scaled.numpy().astype(np.int64)

    weights['embedding_int8'] = fixed(model.token_embedding.weight, 4, -128, 127)
    weights['final_norm_weight_q8'] = fixed(model.final_norm.weight, 8, -32768, 32767)

    def linear(name, module):
        if not isinstance(module, PowerOfTwoInt8Linear):
            raise TypeError(f'{name}: expected QAT linear')
        with torch.no_grad():
            codes, shift = module.quantized_int8_weight_and_shift()
        weights[name + '_codes_int8'] = codes.cpu().numpy().astype(np.int64)
        weights[name + '_shift'] = np.asarray(shift, dtype=np.int64)

    for layer, (mixer, mlp) in enumerate(zip(model.sequence_mixers, model.mlps, strict=True)):
        projections = {'gate': 'gate_proj', 'candidate': 'cand_proj'} if config.layer_types[layer] == 'mingru' else {
            'query': 'q_proj', 'key': 'k_proj', 'value': 'v_proj', 'output': 'o_proj'}
        for name, attr in projections.items():
            linear(f'layer_{layer}_{name}', getattr(mixer, attr))
        linear(f'layer_{layer}_router', mlp.router)
        for name in ('up', 'down'):
            codes, shifts = [], []
            for expert in getattr(mlp, name):
                with torch.no_grad():
                    code, shift = expert.quantized_int8_weight_and_shift()
                codes.append(code.cpu().numpy().astype(np.int64))
                shifts.append(shift)
            weights[f'layer_{layer}_{name}_codes_int8'] = np.stack(codes)
            weights[f'layer_{layer}_{name}_shift'] = np.asarray(shifts, dtype=np.int64)
    for name in ('class_head', 'token_head', 'copy_gate'):
        linear(name, getattr(model, name))
    return weights


def write_stage3_ir(weights: dict, output: Path, provenance: dict) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    tensors = []
    layers = []
    for name, value in weights.items():
        if name in ('layer_types', 'tables'):
            continue
        dtype = '<i1' if name.endswith('_codes_int8') or name == 'embedding_int8' else '<i2'
        array = np.asarray(value, dtype=dtype)
        if array.ndim == 0:
            array = array.reshape(1)
        blob.extend(b'\x00' * (-len(blob) % 4))
        payload = array.tobytes()
        tensors.append({'tensor_name': name, 'dtype': 'int8' if dtype == '<i1' else 'int16', 'shape': list(array.shape),
                            'blob_offset_bytes': len(blob), 'blob_length_bytes': len(payload),
                            'is_scalar': np.asarray(value).ndim == 0})
        if name.endswith('_codes_int8'):
            layer_tensor = dict(tensors[-1], tensor_name='weights',
                                shape=[int(np.prod(array.shape[:-1])), array.shape[-1]])
            layers.append({'layer_name': name, 'layer_type': 'dense_int8',
                           'weight_format': 'int8_power_of_two',
                           'input_shape': [array.shape[-1]], 'output_shape': [layer_tensor['shape'][0]],
                           'tensors': [layer_tensor]})
        blob.extend(payload)
    metadata = {'format': 'eclipse_stage3_int8_v1', 'measurement_source': '[host-int]',
                    'layer_types': weights['layer_types'], 'tables': weights['tables'], 'tensors': tensors,
                    'blob_file': 'weights.bin', 'blob_sha256': hashlib.sha256(blob).hexdigest(), 'provenance': provenance}
    metadata.update(format_version=1, model_name='stage3_student', layer_connection='independent', layers=layers)
    validate_eclipse_ir(metadata, len(blob))
    (output / 'weights.bin').write_bytes(blob)
    path = output / 'model.json'
    path.write_text(json.dumps(metadata, indent=2) + '\n')
    return path


def load_stage3_ir(path: Path) -> dict:
    metadata = json.loads(path.read_text())
    if metadata['format'] != 'eclipse_stage3_int8_v1' or metadata['blob_file'] != 'weights.bin':
        raise ValueError('unsupported Stage 3 IR')
    blob = (path.parent / 'weights.bin').read_bytes()
    if hashlib.sha256(blob).hexdigest() != metadata['blob_sha256']:
        raise ValueError('IR blob hash mismatch')
    validate_eclipse_ir(metadata, len(blob))
    weights = {name: metadata[name] for name in ('layer_types', 'tables')}
    offset = 0
    for tensor in metadata['tensors']:
        dtype = np.dtype({'int8': '<i1', 'int16': '<i2'}[tensor['dtype']])
        offset += -offset % 4
        shape = tensor['shape']
        length = int(np.prod(shape)) * dtype.itemsize
        if (dtype.str not in ('|i1', '<i2') or length != tensor['blob_length_bytes']
                or tensor['blob_offset_bytes'] != offset or offset + length > len(blob)):
            raise ValueError('invalid tensor descriptor')
        array = np.frombuffer(blob[offset:offset + length], dtype=dtype).reshape(shape).astype(np.int64)
        weights[tensor['tensor_name']] = array.reshape(()) if tensor.get('is_scalar') else array
        offset += length
    if offset != len(blob):
        raise ValueError('unreferenced IR bytes')
    return weights


def export_checkpoint(checkpoint: Path, config_path: Path, output: Path):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = json.loads(config_path.read_text())['config']
    saved_cfg = {**saved['config'], 'layer_types': tuple(saved['config']['layer_types'])}
    frozen_cfg = {**config, 'layer_types': tuple(config['layer_types'])}
    if Stage3Config(**saved_cfg) != Stage3Config(**frozen_cfg):
        raise ValueError('checkpoint and frozen config differ')
    model = Stage3LanguageModel(Stage3Config(**frozen_cfg)).eval()
    model.load_state_dict(saved['model_state_dict'], strict=True)
    weights = quantize_stage3_model(model)
    provenance = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for name, path in [('checkpoint_sha256', checkpoint), ('config_sha256', config_path)]}
    path = write_stage3_ir(weights, output, provenance)
    loaded = load_stage3_ir(path)
    for name in weights:
        if name not in ('layer_types', 'tables'):
            np.testing.assert_array_equal(weights[name], loaded[name])
    return model, loaded, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('train/configs/stage3_final.json'))
    parser.add_argument('--output', type=Path, default=Path('build/S3-T20'))
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.config, args.output)


if __name__ == '__main__':
    main()
