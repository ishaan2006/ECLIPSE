"""Measure the frozen Stage 3 integer/QAT loss gate without changing any evaluation data."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from compiler.export_stage3_integer_parameters import build_integer_parameter_ir
from reference.stage3_integer_model import IntegerStage3Model
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH, evaluate_bot_token_loss, load_encoded_chat_jsonl
from train.stage3_model import Stage3Config, Stage3LanguageModel

ROOT = Path(__file__).resolve().parents[1]


def validate(checkpoint_path: Path, group_size: int | None = None) -> dict:
    started = time.monotonic()
    torch.set_num_threads(2)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = dict(saved['config'])
    config['layer_types'] = tuple(config['layer_types'])
    qat = Stage3LanguageModel(Stage3Config(**config))
    qat.load_state_dict(saved['model_state_dict'])
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    paths = [ROOT / 'datasets/stage3_chat/eval' / f'{name}_45tok.jsonl'
             for name in ('general', 'name_recall', 'calc')]
    examples = [ex for path in paths for ex in load_encoded_chat_jsonl(path, processor)]
    meta, blob = build_integer_parameter_ir(saved['model_state_dict'], saved['config'])
    packed_bytes = None
    if group_size is not None:
        from compiler.pack_stage3_model import pack_ir, unpack_ir
        packed_metadata, payload = pack_ir(meta, blob, group_size)
        packed_bytes = len(payload)
        meta, blob = unpack_ir(packed_metadata, payload)
    model = IntegerStage3Model(meta, blob)
    qat_loss = evaluate_bot_token_loss(qat, examples, seq_len=128, device='cpu')
    total_nll = 0.0
    count = 0
    for index, ex in enumerate(examples):
        n = min(128, len(ex.token_ids) - 1)
        logits = model.forward_sequence(ex.token_ids[:n]).astype(np.float64) / 128.0
        mask = np.asarray(ex.loss_mask[1:n+1], dtype=bool)
        target = np.asarray(ex.token_ids[1:n+1], dtype=np.int64)[mask]
        selected = logits[mask]
        maximum = selected.max(axis=1)
        nll = np.log(np.exp(selected - maximum[:, None]).sum(axis=1)) + maximum
        nll -= selected[np.arange(target.size), target]
        total_nll += float(nll.sum())
        count += target.size
        if (index + 1) % 10 == 0:
            print(f'evaluated {index + 1}/{len(examples)} conversations', flush=True)
    int_loss = total_nll / count
    return {'checkpoint': str(checkpoint_path), 'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            'eval_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
            'examples': len(examples), 'masked_tokens': int(count), 'qat_label': '[host]',
            'integer_label': '[host-int]', 'qat_loss_nats': qat_loss, 'integer_loss_nats': int_loss,
            'relative_loss_increase': int_loss / qat_loss - 1, 'passes_5_percent': int_loss <= qat_loss * 1.05,
            'elapsed_seconds': time.monotonic() - started, 'group_size': group_size, 'packed_bytes': packed_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--group-size', type=int, choices=(16, 32))
    args = parser.parse_args()
    result = validate(args.checkpoint, args.group_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
