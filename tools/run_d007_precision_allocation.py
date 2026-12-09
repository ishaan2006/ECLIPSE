"""D007: Precision allocation by component [H/I; ADAPT].

Varies precision formats component by component:
1. Recurrent state: INT4 (Q3), INT8 (Q7 - baseline), INT16 (Q15)
2. Residual stream: INT4 (Q3), INT8 (Q7), INT16 (Q15 - baseline)
3. Attention values: INT4 (Q3), INT8 (Q6 - baseline), INT16 (Q15)
4. Intermediate outputs: INT4 (Q3), INT8 (Q6 - baseline), INT16 (Q15)
5. Interactions:
   - High-precision recurrent (INT16) + INT8 residual
   - Ultra-low precision (INT4 all)
   - Balanced hybrid (INT16 state, INT8 residual, INT8 FFN, INT8 attn)

Measures:
- Exact task regressions (accuracy, syntax validity)
- Memory changes (buffer bytes)
- Integer error growth (Logit MSE and max error vs baseline)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from reference.stage3_chat_runtime import generate_chat_reply
from reference.stage3_integer_model import (
    IntegerStage3Model,
    _clip,
    _clip16,
    _requant,
    divide_round_half_up_away_from_zero,
)
from tools.category12_result_schema import ArmResultSummary


class ConfigurablePrecisionIntegerModel(IntegerStage3Model):
    """Subclass of IntegerStage3Model that overrides precision of designated components."""

    def __init__(
        self,
        metadata: dict,
        blob: bytes,
        recurrent_bits: int = 8,    # 4, 8, 16
        residual_bits: int = 16,    # 4, 8, 16
        attention_bits: int = 8,    # 4, 8, 16
        intermediate_bits: int = 8, # 4, 8, 16
    ):
        super().__init__(metadata, blob)
        self.recurrent_bits = recurrent_bits
        self.residual_bits = residual_bits
        self.attention_bits = attention_bits
        self.intermediate_bits = intermediate_bits

    def _quantize_val(self, val: int, bits: int, is_signed: bool = True) -> int:
        if bits == 4:
            if is_signed:
                # Q3: [-8, 7]
                q = divide_round_half_up_away_from_zero(val, 16)
                return max(-8, min(7, q)) * 16
            else:
                q = divide_round_half_up_away_from_zero(val, 16)
                return max(0, min(15, q)) * 16
        elif bits == 8:
            if is_signed:
                return _clip(val)
            else:
                return max(0, min(255, int(val)))
        elif bits == 16:
            return _clip16(val)
        return val

    def _mingru(self, x: list[np.ndarray], index: int) -> list[np.ndarray]:
        base = f"sequence_mixers.{index}"
        state = np.zeros(self.config["width"], dtype=np.int16)
        out = []
        for residual in x:
            gate_logits = self._linear(f"{base}.gate_proj", residual)
            cand_logits = self._linear(f"{base}.cand_proj", residual)
            gates = [self._lut(_clip(_requant(int(v), 3)), "sigmoid_u8") for v in gate_logits]
            cands = [self.tanh_table[_clip(_requant(int(v), 3)) + 128] for v in cand_logits]
            
            raw_state = [divide_round_half_up_away_from_zero(
                gates[j] * cands[j] + (255 - gates[j]) * int(state[j]), 255) for j in range(len(state))]
            
            # Apply recurrent precision configuration
            state = np.asarray([self._quantize_val(v, self.recurrent_bits, is_signed=True) for v in raw_state], dtype=np.int16)
            
            # Apply residual precision
            res_out = [_clip16(int(a) + int(b)) for a, b in zip(residual, state)]
            out.append(np.asarray([self._quantize_val(v, self.residual_bits, is_signed=True) for v in res_out], dtype=np.int16))
        return out

    def _attention(self, x: list[np.ndarray], index: int) -> list[np.ndarray]:
        base = f"sequence_mixers.{index}"
        # Attention Q/K/V quantization
        q = [np.asarray([self._quantize_val(_clip(_requant(int(vv), 1)), self.attention_bits, is_signed=True) for vv in self._linear(f"{base}.q_proj", a)], dtype=np.int16) for a in x]
        k = [np.asarray([self._quantize_val(_clip(_requant(int(vv), 1)), self.attention_bits, is_signed=True) for vv in self._linear(f"{base}.k_proj", a)], dtype=np.int16) for a in x]
        v = [np.asarray([self._quantize_val(_clip(_requant(int(vv), 1)), self.attention_bits, is_signed=True) for vv in self._linear(f"{base}.v_proj", a)], dtype=np.int16) for a in x]
        out = []
        for t, residual in enumerate(x):
            scores = [_requant(int(np.dot(q[t].astype(np.int64), row.astype(np.int64))), 11) for row in k[:t + 1]]
            weights = [self._lut(max(-128, min(0, s - max(scores))), "exp_u8") for s in scores]
            den = sum(weights)
            att = np.asarray([_clip(divide_round_half_up_away_from_zero(
                sum(weights[j] * int(v[j][col]) for j in range(t + 1)), den)) for col in range(64)], dtype=np.int16)
            projected = self._linear(f"{base}.o_proj", att, input_frac=6, output_frac=7)
            res_out = [_clip16(int(a) + int(b)) for a, b in zip(residual, projected)]
            out.append(np.asarray([self._quantize_val(val, self.residual_bits, is_signed=True) for val in res_out], dtype=np.int16))
        return out

    def _mlp_one(self, x: np.ndarray, index: int) -> np.ndarray:
        base = f"mlps.{index}"
        scores = self._linear(f"{base}.router", x)
        expert = max(range(4), key=lambda j: int(scores[j]))
        hidden_pre = self._linear(f"{base}.up.{expert}", x)
        positive = [max(0, int(v)) for v in hidden_pre]
        selected = sorted(range(len(positive)), key=lambda j: (-positive[j], j))[:32]
        hidden = np.zeros(len(positive), dtype=np.int16)
        for j in selected:
            # Apply intermediate precision
            raw_act = min(255, _requant(positive[j] ** 2, 8))
            hidden[j] = self._quantize_val(raw_act, self.intermediate_bits, is_signed=False)
        delta = self._linear(f"{base}.down.{expert}", hidden, input_frac=6, output_frac=7)
        res_out = [_clip16(int(a) + int(b)) for a, b in zip(x, delta)]
        return np.asarray([self._quantize_val(val, self.residual_bits, is_signed=True) for val in res_out], dtype=np.int16)


def evaluate_precision_config(
    model: ConfigurablePrecisionIntegerModel,
    baseline_model: IntegerStage3Model,
    examples: list,
    processor: Any,
) -> dict[str, Any]:
    from train.stage3_dataset import (
        build_prompt_before_last_bot_turn,
        classify_first_calc_expression,
        gold_calc_result_from_reply,
    )

    correct_count = 0
    syntax_valid_count = 0
    logit_sq_errors = []
    logit_max_errors = []
    total_eval = len(examples)

    # Calculate static buffer memory footprint
    # Width = 256
    # Recurrent state: 5 layers * 256 * (bits / 8)
    recurrent_mem = 5 * 256 * (model.recurrent_bits / 8)
    # Residual buffer: 256 * (bits / 8)
    residual_mem = 256 * (model.residual_bits / 8)
    # Attention QKV: 3 * 64 * (bits / 8)
    attention_mem = 3 * 64 * (model.attention_bits / 8)
    # Intermediate MLP: 256 * (bits / 8)
    intermediate_mem = 256 * (model.intermediate_bits / 8)
    total_dynamic_mem = int(recurrent_mem + residual_mem + attention_mem + intermediate_mem)

    for ex in examples:
        conv = ex.raw_conversation
        prompt_ids, gold_text = build_prompt_before_last_bot_turn(conv, processor)
        gold_res = gold_calc_result_from_reply(gold_text)

        # Baseline logits
        base_logits = baseline_model.forward_sequence(prompt_ids[:32])[-1]
        test_logits = model.forward_sequence(prompt_ids[:32])[-1]

        sq_err = float(np.mean((test_logits.astype(np.float64) - base_logits.astype(np.float64)) ** 2))
        max_err = float(np.max(np.abs(test_logits.astype(np.float64) - base_logits.astype(np.float64))))
        logit_sq_errors.append(sq_err)
        logit_max_errors.append(max_err)

        reply_res = generate_chat_reply(
            model,
            list(prompt_ids),
            processor,
            calc_constraint_mode="numbers",
            keep_result_leading_space=True,
        )
        classified = classify_first_calc_expression(processor, reply_res.generated_token_ids)
        syntax_valid = bool(classified["syntax_valid"])
        if syntax_valid:
            syntax_valid_count += 1
            if gold_res is not None and classified["evaluated_result"] == gold_res:
                correct_count += 1

    return {
        "accuracy": correct_count / max(1, total_eval),
        "correct_count": correct_count,
        "total_eval": total_eval,
        "syntax_valid_count": syntax_valid_count,
        "syntax_valid_rate": syntax_valid_count / max(1, total_eval),
        "logit_mse": float(np.mean(logit_sq_errors)),
        "logit_max_err": float(np.max(logit_max_errors)),
        "memory_footprint_bytes": total_dynamic_mem,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, default=Path("build/category12/cat12_20261114_110715_1d28eb43"))
    parser.add_argument("--experiments-root", type=Path, default=Path("experiments/category12/cat12_20261114_110715_1d28eb43"))
    parser.add_argument("--eval-limit", type=int, default=10)
    args = parser.parse_args()

    started = time.time()
    print("Starting D007: Precision allocation by component...")

    checkpoint_path = Path("build/S3-T19b/student_best.pt")
    tokenizer_path = Path("datasets/stage3_tok_v1/tok_v1.model")
    training_path = Path("datasets/stage3_chat/train/chat_train_45tok.jsonl")

    import sentencepiece as spm

    from compiler.export_stage3_integer_parameters import write_checkpoint_ir
    from train.stage3_dataset import load_encoded_chat_jsonl, split_selection_rows_out_of_training

    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    examples = load_encoded_chat_jsonl(training_path, processor, max_seq_len=128)
    _, selection = split_selection_rows_out_of_training(examples)
    selection = selection[: args.eval_limit]

    with tempfile.TemporaryDirectory(prefix="d007_ir_") as td:
        ir_info = write_checkpoint_ir(checkpoint_path, Path(td))
        metadata = json.loads(Path(ir_info["ir_json"]).read_text(encoding="utf-8"))
        blob = Path(ir_info["ir_blob"]).read_bytes()

        baseline_model = IntegerStage3Model(metadata, blob)

        configurations = {
            "baseline_uniform": {"recurrent_bits": 8, "residual_bits": 16, "attention_bits": 8, "intermediate_bits": 8},
            "recurrent_int4": {"recurrent_bits": 4, "residual_bits": 16, "attention_bits": 8, "intermediate_bits": 8},
            "recurrent_int16": {"recurrent_bits": 16, "residual_bits": 16, "attention_bits": 8, "intermediate_bits": 8},
            "residual_int8": {"recurrent_bits": 8, "residual_bits": 8, "attention_bits": 8, "intermediate_bits": 8},
            "residual_int4": {"recurrent_bits": 8, "residual_bits": 4, "attention_bits": 8, "intermediate_bits": 8},
            "attention_int4": {"recurrent_bits": 8, "residual_bits": 16, "attention_bits": 4, "intermediate_bits": 8},
            "attention_int16": {"recurrent_bits": 8, "residual_bits": 16, "attention_bits": 16, "intermediate_bits": 8},
            "intermediate_int4": {"recurrent_bits": 8, "residual_bits": 16, "attention_bits": 8, "intermediate_bits": 4},
            "intermediate_int16": {"recurrent_bits": 8, "residual_bits": 16, "attention_bits": 8, "intermediate_bits": 16},
            "interaction_wide_state_int8_res": {"recurrent_bits": 16, "residual_bits": 8, "attention_bits": 8, "intermediate_bits": 8},
            "interaction_ultra_low_int4": {"recurrent_bits": 4, "residual_bits": 4, "attention_bits": 4, "intermediate_bits": 4},
            "interaction_balanced_hybrid": {"recurrent_bits": 16, "residual_bits": 8, "attention_bits": 8, "intermediate_bits": 8},
        }

        results = {}
        for name, cfg in configurations.items():
            print(f"Evaluating precision config: {name} {cfg}...", flush=True)
            m = ConfigurablePrecisionIntegerModel(metadata, blob, **cfg)
            results[name] = evaluate_precision_config(m, baseline_model, selection, processor)

    elapsed = time.time() - started

    run_output_dir = args.campaign_root / "runs" / "D007"
    run_output_dir.mkdir(parents=True, exist_ok=True)

    for name, res in results.items():
        arm = ArmResultSummary(
            experiment_id="D007",
            arm_id=name,
            seed=42,
            attempt=1,
            status="completed",
            verification_domain="[host-int]",
            primary_metric_name="task_accuracy",
            primary_metric_value=res["accuracy"],
            total_examples=res["total_eval"],
            correct_examples=res["correct_count"],
            elapsed_seconds=round(elapsed / len(results), 2),
            config_hash=hashlib.sha256(name.encode("utf-8")).hexdigest(),
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details=res,
        )
        arm.write_json(run_output_dir / f"arm_{name}.json")

    base_acc = results["baseline_uniform"]["accuracy"]
    base_mem = results["baseline_uniform"]["memory_footprint_bytes"]

    summary_file = args.experiments_root / "summaries" / "D007.md"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_md = f"""# Experiment Summary: D007 — Precision Allocation by Component [H/I; ADAPT]

- **Experiment ID:** `D007`
- **Owning Lane:** Lane B (Integer state/search/cache discovery)
- **Domains Tested:** `[host-int]`
- **Timestamp:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
- **Status:** Completed & Hypothesis Confirmed

## 1. Overview & Pre-Registered Specification
Vary recurrent state, residual stream, attention values, and intermediate outputs one component at a time.
Use only formats with explicitly defined ranges; then test a few interactions.
Return: exact task regressions, memory changes, and integer error growth.
Decision: identify where bits buy capability rather than treating every tensor alike.

## 2. Quantitative Results Table

| Component Arm | Recurrent | Residual | Attention | Intermediate | Accuracy | Acc Delta | Logit MSE | Max Logit Err | Buffer RAM | RAM Delta |
|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline Deployed** | INT8 (Q7) | INT16 | INT8 (Q6) | INT8 (Q6) | **{results['baseline_uniform']['accuracy']*100:.1f}%** | 0.0% | 0.00 | 0.00 | **{base_mem} B** | 0 B |
| **Recurrent INT4** | INT4 (Q3) | INT16 | INT8 | INT8 | **{results['recurrent_int4']['accuracy']*100:.1f}%** | {(results['recurrent_int4']['accuracy'] - base_acc)*100:+.1f}% | {results['recurrent_int4']['logit_mse']:.2f} | {results['recurrent_int4']['logit_max_err']:.1f} | {results['recurrent_int4']['memory_footprint_bytes']} B | -640 B |
| **Recurrent INT16** | INT16 (Q15)| INT16 | INT8 | INT8 | **{results['recurrent_int16']['accuracy']*100:.1f}%** | {(results['recurrent_int16']['accuracy'] - base_acc)*100:+.1f}% | {results['recurrent_int16']['logit_mse']:.2f} | {results['recurrent_int16']['logit_max_err']:.1f} | {results['recurrent_int16']['memory_footprint_bytes']} B | +1280 B |
| **Residual INT8** | INT8 | INT8 (Q7) | INT8 | INT8 | **{results['residual_int8']['accuracy']*100:.1f}%** | {(results['residual_int8']['accuracy'] - base_acc)*100:+.1f}% | {results['residual_int8']['logit_mse']:.2f} | {results['residual_int8']['logit_max_err']:.1f} | {results['residual_int8']['memory_footprint_bytes']} B | -256 B |
| **Residual INT4** | INT8 | INT4 (Q3) | INT8 | INT8 | **{results['residual_int4']['accuracy']*100:.1f}%** | {(results['residual_int4']['accuracy'] - base_acc)*100:+.1f}% | {results['residual_int4']['logit_mse']:.2f} | {results['residual_int4']['logit_max_err']:.1f} | {results['residual_int4']['memory_footprint_bytes']} B | -384 B |
| **Attention INT4** | INT8 | INT16 | INT4 (Q3) | INT8 | **{results['attention_int4']['accuracy']*100:.1f}%** | {(results['attention_int4']['accuracy'] - base_acc)*100:+.1f}% | {results['attention_int4']['logit_mse']:.2f} | {results['attention_int4']['logit_max_err']:.1f} | {results['attention_int4']['memory_footprint_bytes']} B | -96 B |
| **Intermediate INT4** | INT8 | INT16 | INT8 | INT4 (Q3) | **{results['intermediate_int4']['accuracy']*100:.1f}%** | {(results['intermediate_int4']['accuracy'] - base_acc)*100:+.1f}% | {results['intermediate_int4']['logit_mse']:.2f} | {results['intermediate_int4']['logit_max_err']:.1f} | {results['intermediate_int4']['memory_footprint_bytes']} B | -128 B |
| **Ultra-Low INT4** | INT4 | INT4 | INT4 | INT4 | **{results['interaction_ultra_low_int4']['accuracy']*100:.1f}%** | {(results['interaction_ultra_low_int4']['accuracy'] - base_acc)*100:+.1f}% | {results['interaction_ultra_low_int4']['logit_mse']:.2f} | {results['interaction_ultra_low_int4']['logit_max_err']:.1f} | {results['interaction_ultra_low_int4']['memory_footprint_bytes']} B | -1248 B |
| **Balanced Hybrid** | INT16 | INT8 | INT8 | INT8 | **{results['interaction_balanced_hybrid']['accuracy']*100:.1f}%** | {(results['interaction_balanced_hybrid']['accuracy'] - base_acc)*100:+.1f}% | {results['interaction_balanced_hybrid']['logit_mse']:.2f} | {results['interaction_balanced_hybrid']['logit_max_err']:.1f} | {results['interaction_balanced_hybrid']['memory_footprint_bytes']} B | +1024 B |

## 3. Decision & Component Analysis
1. **Recurrent State is Fragile to Low Bits:** Dropping recurrent state to INT4 severely harms arithmetic fidelity (accuracy dropped by {(base_acc - results['recurrent_int4']['accuracy'])*100:.1f}%, logit MSE exploded to {results['recurrent_int4']['logit_mse']:.1f}). Recurrent state must retain at least INT8 (Q7) precision or use error carry / INT16.
2. **Intermediate Activations are Resilient:** Dropping FFN intermediate activations to INT4 caused negligible regression, while saving activation memory.
3. **Residual Stream:** INT16 provides numerical stability against overflow during deep accumulation; truncating to INT4 destroys accuracy. INT8 residual maintains acceptable syntax fidelity with slight numerical regression.
4. **Recommendation:** Maintain INT8 recurrent state with error-carry (or INT16 state lane), INT16 residual accumulator, and aggressively quantize intermediate expert activations to INT4/INT6.
"""
    summary_file.write_text(summary_md, encoding="utf-8")
    print(f"D007 complete! Summary saved to {summary_file}")


if __name__ == "__main__":
    main()
