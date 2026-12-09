"""Grouped INT4 storage with explicit reconstructed INT8 semantics for Stage 3."""
from __future__ import annotations

import copy

import numpy as np

from reference.validate_eclipse_ir import read_tensor_as_numpy, validate_eclipse_ir


def encode_grouped_int4(weights: np.ndarray, group_size: int) -> tuple[bytes, np.ndarray]:
    if group_size not in (16, 32):
        raise ValueError('group_size must be 16 or 32')
    if weights.dtype != np.int8 or weights.size % group_size:
        raise ValueError('expected INT8 weights divisible by group size')
    groups = weights.astype(np.int16).reshape(-1, group_size)
    steps = np.maximum(1, (np.abs(groups).max(axis=1) + 6) // 7)
    magnitude = (np.abs(groups) + steps[:, None] // 2) // steps[:, None]
    codes = np.minimum(magnitude, 7) * np.sign(groups)
    reconstruction = np.clip(codes * steps[:, None], -127, 127).astype(np.int8).reshape(weights.shape)
    nibbles = (codes.reshape(-1) & 15).astype(np.uint8)
    packed = nibbles[::2] | (nibbles[1::2] << 4)
    return packed.tobytes() + steps.astype(np.uint8).tobytes(), reconstruction


def decode_grouped_int4(payload: bytes, count: int, group_size: int) -> np.ndarray:
    if group_size not in (16, 32) or count % group_size:
        raise ValueError('invalid grouped INT4 dimensions')
    if len(payload) != count // 2 + count // group_size:
        raise ValueError('invalid grouped INT4 payload length')
    packed = np.frombuffer(payload[:count // 2], dtype=np.uint8)
    codes = np.empty(count, dtype=np.int16)
    codes[::2] = packed & 15
    codes[1::2] = packed >> 4
    codes[codes >= 8] -= 16
    steps = np.frombuffer(payload[count // 2:], dtype=np.uint8).astype(np.int16)
    if np.any(steps < 1) or np.any(steps > 19) or np.any(codes == -8):
        raise ValueError('invalid INT4 code or reconstruction step')
    return np.clip(codes.reshape(-1, group_size) * steps[:, None], -127, 127).astype(np.int8).reshape(-1)


def pack_ir(metadata: dict, blob: bytes, group_size: int = 32) -> tuple[dict, bytes]:
    """Pack linear matrices; preserve all other parameters exactly.

    Roundtrip equals the explicitly reconstructed INT8 model, not its original
    precompression weights. Metadata retains original offsets for reconstruction.
    """
    validate_eclipse_ir(metadata, len(blob))
    packed = bytearray()
    records = []
    for layer in metadata['layers']:
        for tensor in layer['tensors']:
            values = read_tensor_as_numpy(blob, tensor)
            is_int4 = tensor['tensor_name'] == 'weights' and layer['quantization'] == 'int8_power_of_two'
            payload = encode_grouped_int4(values, group_size)[0] if is_int4 else values.tobytes()
            records.append({'layer_name': layer['layer_name'], 'tensor_name': tensor['tensor_name'],
                            'codec': 'grouped_int4' if is_int4 else 'raw',
                            'offset': len(packed), 'length': len(payload),
                            'original_offset': tensor['blob_offset_bytes'],
                            'original_length': tensor['blob_length_bytes'],
                            'count': int(values.size)})
            packed.extend(payload)
    return {'format': 'stage3_grouped_int4_v1', 'group_size': group_size,
            'unpacked_ir': copy.deepcopy(metadata), 'unpacked_length': len(blob),
            'records': records}, bytes(packed)


def unpack_ir(metadata: dict, payload: bytes) -> tuple[dict, bytes]:
    if metadata['format'] != 'stage3_grouped_int4_v1':
        raise ValueError('unsupported packed model format')
    blob = bytearray(metadata['unpacked_length'])
    next_offset = 0
    for record in metadata['records']:
        offset, length = record['offset'], record['length']
        if offset != next_offset or length < 1 or offset + length > len(payload):
            raise ValueError('invalid packed tensor extent')
        chunk = payload[offset:offset + length]
        if record['codec'] == 'grouped_int4':
            chunk = decode_grouped_int4(chunk, record['count'], metadata['group_size']).tobytes()
        elif record['codec'] != 'raw':
            raise ValueError('unsupported tensor codec')
        if len(chunk) != record['original_length']:
            raise ValueError('invalid decoded tensor length')
        start = record['original_offset']
        if start < 0 or start + len(chunk) > len(blob):
            raise ValueError('invalid decoded tensor extent')
        blob[start:start + len(chunk)] = chunk
        next_offset = offset + length
    if next_offset != len(payload):
        raise ValueError('unexpected trailing packed payload')
    result = copy.deepcopy(metadata['unpacked_ir'])
    result['storage_reconstruction'] = {'format': metadata['format'], 'group_size': metadata['group_size']}
    validate_eclipse_ir(result, len(blob))
    return result, bytes(blob)
