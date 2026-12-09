"""E038 selection-only loop, activation, error-direction, k, and copy diagnostics [host]."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    evaluate_arithmetic_eval_metrics,
    evaluate_bot_token_loss,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel
from train.train_stage3_teacher import MODEL_ARGUMENTS, choose_device

sys.path.append(str(ROOT / "third_party/llama2.c"))
from model import ModelArgs, Transformer


class TeacherSequenceWrapper(torch.nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer

    def forward(self, tokens):
        return self.transformer(tokens, targets=tokens)


def load_models(device: str):
    cfg_raw = json.loads((ROOT / "train/configs/stage3_final.json").read_text())
    cfg = dict(cfg_raw["config"])
    cfg["layer_types"] = tuple(cfg["layer_types"])
    student = Stage3LanguageModel(Stage3Config(**cfg)).to(device)
    saved = torch.load(ROOT / "build/S3-T19b/student_best.pt", map_location=device, weights_only=False)
    student.load_state_dict(saved["model_state_dict"])
    student.eval()
    teacher_saved = torch.load(ROOT / "build/S3-T18b/teacher_chat.pt", map_location=device, weights_only=False)
    base = Transformer(ModelArgs(**teacher_saved.get("model_arguments", MODEL_ARGUMENTS))).to(device)
    base.load_state_dict(teacher_saved["model_state_dict"])
    teacher = TeacherSequenceWrapper(base).to(device).eval()
    return student, teacher


@torch.no_grad()
def greedy(model, prompt, processor, mode, device, top_k=32):
    generated, calc = [], False
    original = [m.top_k for m in model.mlps] if isinstance(model, Stage3LanguageModel) else None
    if original is not None:
        for mlp in model.mlps:
            mlp.top_k = top_k
    while len(generated) < 45:
        ids = prompt + generated
        logits = model(torch.tensor([ids[-128:]], dtype=torch.long, device=device))[0, -1]
        tok = int(torch.argmax(logits).item())
        if tok == END_TOKEN_ID:
            break
        generated.append(tok)
        if mode != "none" and tok == CALC_CLOSE_ID and calc:
            calc = False
            result = ""  # Evaluate the expression since <calc>.
            text = processor.decode(generated)
            start = text.rfind("<calc>")
            end = text.rfind("</calc>")
            if start >= 0 and end >= start:
                from reference.stage3_calc_evaluator import evaluate_expression_or_error
                result = evaluate_expression_or_error(text[start + 6:end])
            ids_for_result = processor.encode(result, out_type=int)
            if mode == "strip929" and ids_for_result and ids_for_result[0] == 929:
                ids_for_result = ids_for_result[1:]
            generated.extend(ids_for_result[: max(0, 45-len(generated))])
        elif tok == CALC_OPEN_ID:
            calc = True
    if original is not None:
        for mlp, k in zip(model.mlps, original):
            mlp.top_k = k
    return processor.decode([x for x in generated if x != END_TOKEN_ID])


def token_classes(ids, processor):
    labels, inside, after_result = [], False, False
    for token in ids:
        if token == CALC_OPEN_ID:
            inside = True
            after_result = False
            labels.append("control")
        elif token == CALC_CLOSE_ID:
            labels.append("control")
            inside = False
            after_result = True
        else:
            piece = processor.decode([token])
            labels.append("text_after_result" if after_result and any(c.isdigit() for c in piece) else
                          "expr_digit" if inside and any(c.isdigit() for c in piece) else
                          "operator" if inside and any(c in "+-*/%" for c in piece) else
                          "bracket" if inside and any(c in "()" for c in piece) else
                          "text" if not inside else "other")
            if after_result and not any(c.isdigit() for c in piece):
                after_result = False
    return labels


@torch.no_grad()
def main():
    device = choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    student, teacher = load_models(device)
    chat = load_encoded_chat_jsonl(ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl", processor)
    _, rows = split_selection_rows_out_of_training(chat)
    if len(rows) != 133:
        raise AssertionError(f"expected fixed 133-row selection split, got {len(rows)}")
    out = ROOT / "experiments/E038_error_localization"
    results = []
    loop_rates = {}
    for name, model in (("student", student), ("teacher", teacher)):
        for mode in ("none", "inject", "strip929"):
            replies = [greedy(model, build_prompt_before_last_bot_turn(r.raw_conversation, processor)[0],
                              processor, mode, device) for r in rows]
            rate = sum(t.count("</calc>") >= 2 for t in replies) / len(rows)
            loop_rates[(name, mode)] = rate
            results.append({"substep":"a_loop", "model":name, "mode":mode, "metric":"repeat_rate",
                            "value":rate, "n":len(rows), "label":"[host]"})

    # Teacher-forced model traces. Each layer MLP's residual delta is observed with hooks.
    layer_stats = {l: {"wrong": [], "right": [], "wrong_a": [], "wrong_b": [], "right_a": [], "right_b": []} for l in range(6)}
    position_classes = ("expression_digit", "operator", "bracket", "calc_close", "text_after_result", "other")
    regimes = {l: {cls:{"K":0.0,"M":0.0,"C":0.0,"K_contrib":0.0,"M_contrib":0.0,"count":0}
                   for cls in position_classes} for l in range(6)}
    wrong_unit_sums = {l: {} for l in range(6)}
    wrong_unit_counts = {l: {} for l in range(6)}
    wrong_positions = []
    copy = {"wrong_hit":0,"wrong_n":0,"right_hit":0,"right_n":0,"wrong_gate":[],"right_gate":[]}
    for ri, ex in enumerate(rows):
        ids = list(ex.token_ids[:-1])
        labels = token_classes(list(ex.token_ids[1:]), processor)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        captured = {}
        attention_input = {}
        final_hidden = {}
        handles=[]
        for li, mlp in enumerate(student.mlps):
            def hook(module, inp, output, li=li, captured=captured):
                captured[li] = (inp[0].detach(), output.detach())
            handles.append(mlp.register_forward_hook(hook))
        handles.append(student.sequence_mixers[3].register_forward_pre_hook(
            lambda module, inp, target=attention_input: target.update({"x": inp[0].detach()})))
        handles.append(student.final_norm.register_forward_hook(
            lambda module, inp, output, target=final_hidden: target.update({"h": output.detach()})))
        logits = student(x)[0]
        for h in handles: h.remove()
        pred = logits.argmax(-1).cpu().tolist()
        attn = student.sequence_mixers[3]
        q = attn.q_proj(attention_input["x"])
        key = attn.k_proj(attention_input["x"])
        if attn.qat:
            q = torch.clamp(torch.round(q * 64.0), -128.0, 127.0) / 64.0
            key = torch.clamp(torch.round(key * 64.0), -128.0, 127.0) / 64.0
        attention_weights = torch.softmax(torch.matmul(q, key.transpose(-2, -1)) / math.sqrt(float(attn.kv_dim)), dim=-1)
        open_positions = [i for i, token in enumerate(ids) if token == CALC_OPEN_ID]
        prompt_limit = open_positions[-1] if open_positions else 0
        for pos, label in enumerate(labels[:len(pred)]):
            if label != "expr_digit":
                continue
            is_wrong = pred[pos] != ex.token_ids[pos+1]
            if is_wrong:
                wrong_positions.append((ids, pos, int(ex.token_ids[pos+1]), int(pred[pos])))
            for li, (inp, out_delta) in captured.items():
                vec = (out_delta[0,pos] - inp[0,pos]).detach().float().cpu().numpy()
                layer_stats[li]["wrong" if is_wrong else "right"].append(vec)
                half = "a" if ri < len(rows)//2 else "b"
                layer_stats[li][("wrong_" if is_wrong else "right_") + half].append(vec)
            # Copy attention diagnostic is a token-presence proxy at layer 3 (attention module index 3).
            gold = int(ex.token_ids[pos+1])
            top_source = int(torch.argmax(attention_weights[0, pos, :pos+1]).item())
            prompt_digit_sources = [source for source in range(prompt_limit)
                                    if ids[source] == gold and any(ch.isdigit() for ch in processor.decode([ids[source]]))]
            hit = top_source in prompt_digit_sources
            bucket = "wrong" if is_wrong else "right"
            copy[bucket+"_n"] += 1
            copy[bucket+"_hit"] += int(hit)
            if student.copy_gate is not None:
                copy[bucket+"_gate"].append(float(torch.sigmoid(student.copy_gate(final_hidden["h"])[0,pos]).item()))

        # K/M/C counts per routed expert unit, at expression digit positions.
        for li, mlp in enumerate(student.mlps):
            layer_input = captured[li][0]
            routed = mlp.router(layer_input).argmax(dim=-1)[0]
            for pos, label in enumerate(labels[:layer_input.shape[1]]):
                cls = "expression_digit" if label == "expr_digit" else label if label in ("operator", "bracket") else (
                    "calc_close" if int(ex.token_ids[pos+1]) == CALC_CLOSE_ID else
                    "text_after_result" if label == "text_after_result" else "other")
                expert_index = int(routed[pos].item())
                a = torch.relu(mlp.up[expert_index](layer_input[:, pos:pos+1])).square()[0, 0]
                selected = torch.topk(a, min(32, a.numel()), largest=True).indices
                top = torch.zeros_like(a, dtype=torch.bool).scatter_(0, selected, True)
                k = (a > 0) & top; m = (a > 0) & ~top; c = a <= 0
                st=regimes[li][cls]; st["K"] += int(k.sum()); st["M"] += int(m.sum()); st["C"] += int(c.sum()); st["count"] += a.numel()
                norm = torch.linalg.vector_norm(mlp.down[expert_index].weight.detach().float(), dim=0)
                st["K_contrib"] += float((a[k]*norm[k]).sum().item()); st["M_contrib"] += float((a[m]*norm[m]).sum().item())
                if label == "expr_digit" and pos < len(pred) and pred[pos] != ex.token_ids[pos+1]:
                    key=(expert_index,)
                    wrong_unit_sums[li].setdefault(expert_index, torch.zeros_like(a).cpu())
                    wrong_unit_sums[li][expert_index] += a.detach().cpu()
                    wrong_unit_counts[li][expert_index] = wrong_unit_counts[li].get(expert_index,0)+1

    # c: directions, split-half cosine and layer concentration.
    directions={}; wrong_counts=[]
    for li, st in layer_stats.items():
        wa=np.asarray(st["wrong"],dtype=np.float64); ra=np.asarray(st["right"],dtype=np.float64)
        aa=np.asarray(st["wrong_a"],dtype=np.float64); bb=np.asarray(st["wrong_b"],dtype=np.float64)
        d=(wa.mean(0) if len(wa) else np.zeros(256))-(ra.mean(0) if len(ra) else np.zeros(256))
        right_a=np.asarray(st["right_a"],dtype=np.float64); right_b=np.asarray(st["right_b"],dtype=np.float64)
        da=(aa.mean(0) if len(aa) else np.zeros(256))-(right_a.mean(0) if len(right_a) else np.zeros(256))
        db=(bb.mean(0) if len(bb) else np.zeros(256))-(right_b.mean(0) if len(right_b) else np.zeros(256))
        cosine=float(np.dot(da,db)/(max(1e-12,np.linalg.norm(da)*np.linalg.norm(db))))
        directions[li]=(d,cosine); wrong_counts.append(len(wa))
        results.append({"substep":"c_direction", "model":"student", "mode":str(li), "metric":"n_wrong_digit_positions",
                        "value":len(wa),"n":len(rows),"label":"[host]"})
        results.append({"substep":"c_direction", "model":"student", "mode":str(li), "metric":"split_cosine",
                        "value":cosine,"n":len(wa),"label":"[host]"})
    norms={li:float(np.linalg.norm(d)) for li,(d,_) in directions.items()}
    top2=sum(sorted(norms.values(),reverse=True)[:2])/max(1e-12,sum(norms.values()))
    for li, (d,cosine) in directions.items():
        results.append({"substep":"c_direction", "model":"student", "mode":str(li), "metric":"direction_norm",
                        "value":norms[li],"n":sum(wrong_counts),"label":"[host]"})
    results.append({"substep":"c_direction", "model":"student", "mode":"all", "metric":"top2_norm_share",
                    "value":top2,"n":sum(wrong_counts),"label":"[host]"})
    # Add each measured layer direction at a wrong digit position and test whether that wrong token rises above gold.
    for li, (direction, _) in directions.items():
        successes=0
        for ids, pos, gold, wrong in wrong_positions:
            delta=torch.tensor(direction,dtype=torch.float32,device=device)
            def inject(module, inputs, output, pos=pos, delta=delta):
                changed=output.clone(); changed[0,pos] += delta; return changed
            handle=student.mlps[li].register_forward_hook(inject)
            adjusted=student(torch.tensor([ids],dtype=torch.long,device=device))[0,pos]
            handle.remove()
            successes += int(float(adjusted[wrong].item()) > float(adjusted[gold].item()))
        results.append({"substep":"c_logit_check", "model":"student", "mode":str(li), "metric":"wrong_over_gold_rate_after_direction",
                        "value":successes/max(1,len(wrong_positions)),"n":len(wrong_positions),"label":"[host]"})
    # d: free-running expression accuracy and masked bot loss on the 133 selection rows only.
    k_correct = {}
    for k in (16,24,32,48,64,128):
        for m in student.mlps: m.top_k=k
        diag=evaluate_arithmetic_eval_metrics(student, rows, processor, device=device, keep_records=True)
        correct=sum(bool(record["answer_correct"]) for record in diag["records"])
        k_correct[k]=[bool(record["answer_correct"]) for record in diag["records"]]
        loss=evaluate_bot_token_loss(student, rows, seq_len=128, device=device)
        for m in student.mlps: m.top_k=32
        results.extend([
            {"substep":"d_k_sweep", "model":"student", "mode":str(k), "metric":"selection_answer_accuracy", "value":correct/max(1,len(rows)), "n":len(rows), "label":"[host]"},
            {"substep":"d_k_sweep", "model":"student", "mode":str(k), "metric":"selection_answer_correct_rows", "value":correct, "n":len(rows), "label":"[host]"},
            {"substep":"d_k_sweep", "model":"student", "mode":str(k), "metric":"bot_token_loss", "value":loss, "n":len(rows), "label":"[host]"},
        ])
    baseline=k_correct[32]
    for k in (16,24,48,64,128):
        b=sum((not base) and candidate for base,candidate in zip(baseline,k_correct[k]))
        c=sum(base and (not candidate) for base,candidate in zip(baseline,k_correct[k]))
        results.append({"substep":"d_k_sweep", "model":"student", "mode":str(k), "metric":"paired_b_wrong_to_right",
                        "value":b,"n":len(rows),"label":"[host]"})
        results.append({"substep":"d_k_sweep", "model":"student", "mode":str(k), "metric":"paired_c_right_to_wrong",
                        "value":c,"n":len(rows),"label":"[host]"})
    for li, classes in regimes.items():
        for cls, st in classes.items():
            total=st["K_contrib"]+st["M_contrib"]
            results.append({"substep":"b_regime", "model":"student", "mode":f"layer{li}/{cls}", "metric":"K_M_C_counts",
                            "value":f"{st['K']},{st['M']},{st['C']}","n":st["count"],"label":"[host]"})
            results.append({"substep":"b_regime", "model":"student", "mode":f"layer{li}/{cls}", "metric":"K_M_output_contribution_share",
                            "value":f"{st['K_contrib']/max(1e-12,total)},{st['M_contrib']/max(1e-12,total)}","n":st["count"],"label":"[host]"})
    # E038c shortlist score: u_hat^T W_down[:,i] times mean wrong-position activation.
    for li, (direction, _) in directions.items():
        if np.linalg.norm(direction) <= 1e-12: continue
        u=torch.tensor(direction/np.linalg.norm(direction),dtype=torch.float32)
        scored=[]
        for expert_index, activation_sum in wrong_unit_sums[li].items():
            down=student.mlps[li].down[expert_index].weight.detach().float().cpu()
            mean_activation=activation_sum/max(1,wrong_unit_counts[li][expert_index])
            scores=(u @ down)*mean_activation
            scored.extend((float(scores[i]),expert_index,i) for i in range(scores.numel()))
        for rank,(score,expert,unit) in enumerate(sorted(scored,reverse=True)[:20],1):
            results.append({"substep":"c_shortlist", "model":"student", "mode":str(li), "metric":f"top{rank}_expert{expert}_unit{unit}_score",
                            "value":score,"n":wrong_counts[li],"label":"[host]"})
    results.append({"substep":"e_copy", "model":"student", "mode":"layer3_attention", "metric":"matching_prompt_digit_hit_rate_wrong",
                    "value":copy["wrong_hit"]/max(1,copy["wrong_n"]),"n":copy["wrong_n"],"label":"[host]"})
    results.append({"substep":"e_copy", "model":"student", "mode":"layer3_attention", "metric":"matching_prompt_digit_hit_rate_right",
                    "value":copy["right_hit"]/max(1,copy["right_n"]),"n":copy["right_n"],"label":"[host]"})
    results.extend([
        {"substep":"e_copy", "model":"student", "mode":"copy_gate", "metric":"mean_gate_wrong",
         "value":float(np.mean(copy["wrong_gate"])) if copy["wrong_gate"] else 0.0,"n":len(copy["wrong_gate"]),"label":"[host]"},
        {"substep":"e_copy", "model":"student", "mode":"copy_gate", "metric":"mean_gate_right",
         "value":float(np.mean(copy["right_gate"])) if copy["right_gate"] else 0.0,"n":len(copy["right_gate"]),"label":"[host]"},
    ])
    with (out/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["substep","model","mode","metric","value","n","label"]); writer.writeheader(); writer.writerows(results)
    summary={"selection_rows":len(rows),"loop_rates":{f"{m}/{mode}":v for (m,mode),v in loop_rates.items()},
             "wrong_digit_positions":wrong_counts[0],"direction_cosines":{str(k):v[1] for k,v in directions.items()},
             "top2_direction_norm_share":top2,
             "copy":{"wrong_hit_rate":copy["wrong_hit"]/max(1,copy["wrong_n"]),"wrong_n":copy["wrong_n"],
                     "right_hit_rate":copy["right_hit"]/max(1,copy["right_n"]),"right_n":copy["right_n"],
                     "mean_gate_wrong":float(np.mean(copy["wrong_gate"])) if copy["wrong_gate"] else 0.0,
                     "mean_gate_right":float(np.mean(copy["right_gate"])) if copy["right_gate"] else 0.0}}
    (out/"raw_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
