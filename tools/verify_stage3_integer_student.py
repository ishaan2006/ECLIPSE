"""[host-int] Regenerate Stage 3 golden vectors and compare masked bot loss with frozen QAT.

Float cross entropy and decoded text are reporting only, outside the integer forward path.
The arithmetic 150-row eval is deliberately not used by this build verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from compiler.export_stage3_student_into_eclipse_ir import export_checkpoint
from reference.stage3_integer_student_reference import (
    Stage3StudentIntegerState,
    consume_token_and_compute_logits,
    generate_greedy_tokens,
)
from train.stage3_dataset import load_encoded_chat_jsonl

FIXED_PROMPTS = ('<ste><user>what is 6 times 8?<bot>',
                 '<ste><user>convert 100 centimeters to meters.<bot>',
                 '<normal><user>Hello.<bot>')


def masked_loss_pair(model, weights, examples):
    """Score exactly the same next-token positions with injected-result masks in both paths."""
    integer_sum = qat_sum = 0.0
    count = 0
    for example in examples:
        ids = example.token_ids
        with torch.no_grad():
            qat = model(torch.tensor([ids[:-1]], dtype=torch.long))[0].double().numpy()
        state = Stage3StudentIntegerState()
        for position, token in enumerate(ids[:-1]):
            integer = consume_token_and_compute_logits(weights, state, token).astype(np.float64) / 256
            if example.loss_mask[position + 1]:
                target = ids[position + 1]
                for scores, is_integer in ((integer, True), (qat[position], False)):
                    maximum = float(scores.max())
                    loss = maximum + float(np.log(np.exp(scores - maximum).sum())) - float(scores[target])
                    if is_integer:
                        integer_sum += loss
                    else:
                        qat_sum += loss
                count += 1
    if count == 0:
        raise ValueError('no scored bot tokens')
    return {'integer_bot_loss': integer_sum / count, 'qat_bot_loss': qat_sum / count,
                'scored_bot_tokens': count, 'conversations': len(examples),
                'relative_loss_increase': integer_sum / qat_sum - 1,
                'within_five_percent': integer_sum <= qat_sum * 1.05}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, weights, provenance = export_checkpoint(args.checkpoint, Path('train/configs/stage3_final.json'), Path('build/S3-T20'))
    tokenizer_path = args.data_root / 'stage3_tok_v1/tok_v1.model'
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    provenance['tokenizer_sha256'] = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    vectors = []
    output = Path('golden/stage3')
    output.mkdir(parents=True, exist_ok=True)
    for case_index, prompt in enumerate(FIXED_PROMPTS):
        ids = processor.encode(prompt)
        tokens, hashes = generate_greedy_tokens(weights, ids, 32, end_token_id=5)
        # Repeat from fresh state; no checkpoint reads or float weights in inference.
        assert (tokens, hashes) == generate_greedy_tokens(weights, ids, 32, end_token_id=5)
        input_file = f'case_{case_index:03d}_input.bin'
        expected_file = f'case_{case_index:03d}_expected_output.bin'
        (output / input_file).write_bytes(np.asarray(ids, dtype='<u2').tobytes())
        (output / expected_file).write_bytes(b''.join(struct.pack('<HI', token, fingerprint)
                                                     for token, fingerprint in zip(tokens, hashes, strict=True)))
        vectors.append({'input_file': input_file, 'expected_file': expected_file, 'prompt': prompt, 'prompt_token_ids': ids, 'generated_token_ids': tokens,
                            'logit_fnv1a32': hashes, 'decoded': processor.decode(tokens)})
    output = Path('golden/stage3')
    output.mkdir(parents=True, exist_ok=True)
    payload = {'measurement_source': '[host-int]', 'provenance': provenance,
                   'logit_format': 'little-endian signed int32 Q8; FNV-1a32 over 1024 logits',
                   'binary_layout': 'input: uint16 LE token IDs; output: repeated uint16 LE generated ID + uint32 LE logit hash',
                   'generation': 'raw greedy, 32 new tokens maximum, stop at <end>; no calc injection',
                   'tables': weights['tables'], 'vectors': vectors}
    (output / 'manifest.json').write_text(json.dumps(payload, indent=2) + '\n')
    examples = []
    sources = {}
    for name in ('general_45tok.jsonl', 'name_recall_45tok.jsonl', 'calc_45tok.jsonl'):
        path = args.data_root / 'stage3_chat/eval' / name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        examples.extend(load_encoded_chat_jsonl(path, processor))
    report = masked_loss_pair(model, weights, examples)
    report.update(measurement_source='[host-int] vs [host] QAT', provenance=provenance, eval_sha256=sources)
    (output / 'quality.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
