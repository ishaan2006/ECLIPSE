"""X46 [host]: teacher-forced argmax vs gold on the gold calc-expression span, split by free-generation outcome."""
import json
from pathlib import Path

import sentencepiece as spm
import torch

from tools.ffn_observatory.research.selection_baseline import (
    CHAT_TRAIN_PATH,
    _load_student,
    require_selection_size,
)
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
records = [json.loads(line) for line in (ROOT / "experiments/O1_selection_baseline/records_raw_no_injection.jsonl").read_text().splitlines() if line.strip()]
processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
_, rows = split_selection_rows_out_of_training(load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor))
require_selection_size(len(rows))
assert len(records) == 133
model = _load_student(ROOT / "build/S3-T19b/student_best.pt", "mps")
bot = processor.piece_to_id("<bot>")
open_id = processor.piece_to_id("<calc>")
close_id = processor.piece_to_id("</calc>")

lines = ["row_id,passing,expression_tokens,tf_errors,first_tf_error_index"]
per_row = []
for index, (example, record) in enumerate(zip(rows, records, strict=True)):
    ids = list(example.token_ids)
    last_bot = max(i for i, t in enumerate(ids) if t == bot)
    o = next((i for i in range(last_bot, len(ids)) if ids[i] == open_id), None)
    c = next((i for i in range(o or 0, len(ids)) if ids[i] == close_id), None) if o is not None else None
    if o is None or c is None:
        continue
    with torch.no_grad():
        logits = model(torch.tensor([ids[: c + 1]], device="mps"))[0]
    predicted = logits.argmax(-1).cpu().tolist()
    span = list(range(o + 1, c + 1))  # gold tokens after <calc> through </calc>
    errors = [j for j in span if predicted[j - 1] != ids[j]]
    passing = bool(record["verdict"]["numerical_correct"])
    per_row.append((passing, len(span), len(errors)))
    lines.append(f"{record['row_id']},{int(passing)},{len(span)},{len(errors)},{(errors[0] - o - 1) if errors else -1}")
(OUT / "results.csv").write_text("\n".join(lines) + "\n")

fail = [r for r in per_row if not r[0]]
ok = [r for r in per_row if r[0]]
fail_with_error = sum(1 for r in fail if r[2] > 0)
ok_acc = 1 - sum(r[2] for r in ok) / sum(r[1] for r in ok)
fail_acc = 1 - sum(r[2] for r in fail) / sum(r[1] for r in fail)
summary = {
    "label": "[host]", "rows_with_calc_span": len(per_row), "rows_total": len(records),
    "passing_rows": len(ok), "failing_rows": len(fail),
    "failing_rows_with_tf_error": fail_with_error,
    "failing_rows_with_tf_error_fraction": fail_with_error / len(fail),
    "passing_tf_expression_token_accuracy": ok_acc,
    "failing_tf_expression_token_accuracy": fail_acc,
    "passing_rows_with_tf_error": sum(1 for r in ok if r[2] > 0),
    "P1_threshold_rows": 40, "P2_threshold": 0.98,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
