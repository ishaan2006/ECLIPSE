"""E039 INT8 down-projection edits for the E038 counterfactual loop direction [host]."""
from __future__ import annotations

import copy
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
from train.run_e038_localization import load_models
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    evaluate_arithmetic_eval_metrics,
    evaluate_bot_token_loss,
    evaluate_story_validation_loss,
    gold_calc_result_from_reply,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)
from train.train_stage3_teacher import choose_device


def one_sided_sign_p(b: int, c: int) -> float:
    if b <= c:
        return 1.0
    return sum(math.comb(b+c, i) for i in range(b, b+c+1)) / (2 ** (b+c))


@torch.no_grad()
def generate_injected_ids(model, prompt, processor, device):
    generated=[]; calc_open=False; close_count=0; repeated=[]; ordinary=[]
    while len(generated)<45:
        context=(prompt+generated)[-128:]
        next_id=int(torch.argmax(model(torch.tensor([context],dtype=torch.long,device=device))[0,-1]).item())
        if next_id==END_TOKEN_ID: break
        absolute_pos=len(prompt)+len(generated)
        did_close_calc=next_id==CALC_CLOSE_ID and calc_open
        if next_id==CALC_CLOSE_ID:
            close_count+=1
            (ordinary if close_count==1 or calc_open else repeated).append(absolute_pos)
            if calc_open:
                calc_open=False
        generated.append(next_id)
        if next_id==CALC_OPEN_ID:
            calc_open=True
        elif did_close_calc:
            # Runtime result injection follows the first syntactically opened calculation.
            from reference.stage3_calc_evaluator import evaluate_expression_or_error
            text=processor.decode(generated)
            start=text.rfind("<calc>"); end=text.rfind("</calc>")
            if start>=0 and end>=start:
                res=evaluate_expression_or_error(text[start+6:end])
                result_ids=processor.encode(res,out_type=int)
                if result_ids and result_ids[0]==929: result_ids=result_ids[1:]
                generated.extend(result_ids[:max(0,45-len(generated))])
    return generated,repeated,ordinary


@torch.no_grad()
def collect_loop_directions(student, rows, processor, device):
    deltas={l:{"repeat":[],"ordinary":[]} for l in range(6)}
    activations={l:{} for l in range(6)}
    for ex in rows:
        prompt,_=build_prompt_before_last_bot_turn(ex.raw_conversation,processor)
        generated,repeated,ordinary=generate_injected_ids(student,prompt,processor,device)
        if not repeated and not ordinary: continue
        ids=prompt+generated
        captured={}
        handles=[]
        for layer,mlp in enumerate(student.mlps):
            def hook(module,inputs,output,layer=layer,captured=captured):
                captured[layer]=(inputs[0].detach(),output.detach())
            handles.append(mlp.register_forward_hook(hook))
        student(torch.tensor([ids[-128:]],dtype=torch.long,device=device))
        for handle in handles: handle.remove()
        offset=max(0,len(ids)-128)
        for layer,(layer_input,layer_output) in captured.items():
            delta=(layer_output-layer_input)[0]
            for absolute in repeated:
                local=absolute-offset
                if 0<=local<delta.shape[0]: deltas[layer]["repeat"].append(delta[local].cpu().float().numpy())
            for absolute in ordinary:
                local=absolute-offset
                if 0<=local<delta.shape[0]: deltas[layer]["ordinary"].append(delta[local].cpu().float().numpy())
            router=student.mlps[layer].router(layer_input).argmax(-1)[0]
            for absolute in repeated:
                local=absolute-offset
                if not 0<=local<layer_input.shape[1]: continue
                expert=int(router[local].item()); mlp=student.mlps[layer]
                act=torch.relu(mlp.up[expert](layer_input[:,local:local+1])).square()[0,0]
                if expert not in activations[layer]: activations[layer][expert]=[]
                activations[layer][expert].append(act.cpu())
    directions={}; shortlist={}
    for layer,parts in deltas.items():
        r=np.asarray(parts["repeat"],dtype=np.float64); n=np.asarray(parts["ordinary"],dtype=np.float64)
        if not len(r) or not len(n):
            directions[layer]=np.zeros(256,dtype=np.float64); shortlist[layer]=[]; continue
        direction=r.mean(0)-n.mean(0); directions[layer]=direction
        if np.linalg.norm(direction)<1e-12:
            shortlist[layer]=[]; continue
        unit=torch.tensor(direction/np.linalg.norm(direction),dtype=torch.float32)
        scored=[]
        for expert,rows_act in activations[layer].items():
            mean_act=torch.stack(rows_act).mean(0)
            down=student.mlps[layer].down[expert].weight.detach().cpu().float()
            score=(unit@down)*mean_act
            scored.extend((float(score[i]),expert,i) for i in range(score.numel()))
        shortlist[layer]=[(expert,index,score) for score,expert,index in sorted(scored,reverse=True)]
    return directions,shortlist,{layer:(len(x["repeat"]),len(x["ordinary"])) for layer,x in deltas.items()}


@torch.no_grad()
def score_rows(model, rows, processor, device):
    correct=[]; syntax=[]
    for ex in rows:
        prompt,gold=build_prompt_before_last_bot_turn(ex.raw_conversation,processor)
        ids,_,_=generate_injected_ids(model,prompt,processor,device)
        classified=classify_first_calc_expression(processor,ids)
        expected=gold_calc_result_from_reply(gold)
        correct.append(bool(classified["syntax_valid"] and expected is not None and classified["evaluated_result"]==expected))
        syntax.append(bool(classified["syntax_valid"]))
    return correct,syntax


def apply_edit(base, config, directions, shortlist):
    edited=copy.deepcopy(base); clamped=0; changed=0
    layers=config["layers"]; alpha=config["alpha"]; width=config["width"]
    with torch.no_grad():
        for layer in layers:
            direction=directions[layer]
            if np.linalg.norm(direction)<1e-12: continue
            unit=torch.tensor(direction/np.linalg.norm(direction),dtype=torch.float32,device=next(edited.parameters()).device)
            selected=shortlist[layer][:width]
            for expert,index,_ in selected:
                module=edited.mlps[layer].down[expert]
                shift=module.current_shift(); scale=float(1<<shift)
                codes,_=module.quantized_int8_weight_and_shift()
                old_codes=codes[:,index]
                w=old_codes/scale
                candidate=w-alpha*torch.dot(unit,w)*unit
                raw=torch.round(candidate*scale)
                clamped += int(((raw < -127)|(raw > 127)).sum().item())
                new_codes=raw.clamp(-127,127)
                changed += int((new_codes!=old_codes).sum().item())
                module.weight[:,index].copy_(new_codes/scale)
    return edited,clamped,changed


def main():
    device=choose_device(); processor=spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    student,_=load_models(device)
    train=load_encoded_chat_jsonl(ROOT/"datasets/stage3_chat/train/chat_train_45tok.jsonl",processor)
    _,rows=split_selection_rows_out_of_training(train)
    if len(rows)!=133: raise AssertionError(f"expected 133 selection rows, got {len(rows)}")
    directions,shortlist,position_counts=collect_loop_directions(student,rows,processor,device)
    layer_order=sorted(range(6),key=lambda li:float(np.linalg.norm(directions[li])),reverse=True)
    baseline,baseline_syntax=score_rows(student,rows,processor,device)
    records=[]; candidates=[]
    for n_layers in (1,2):
        for alpha in (0.5,1.0):
            for width in (8,16,32):
                cfg={"layers":layer_order[:n_layers],"alpha":alpha,"width":width}
                model,clamp_count,changed=apply_edit(student,cfg,directions,shortlist)
                if clamp_count:
                    records.append({"config":cfg,"status":"rejected_clamp","clamped_codes":clamp_count,
                                    "changed_codes":changed,"changed_code_share":changed/4405760})
                    continue
                correct,syntax=score_rows(model,rows,processor,device)
                b=sum(not before and after for before,after in zip(baseline,correct))
                c=sum(before and not after for before,after in zip(baseline,correct))
                p=one_sided_sign_p(b,c)
                loss=evaluate_bot_token_loss(model,rows,seq_len=128,device=device)
                rec={"config":cfg,"status":"scored","b":b,"c":c,"net":b-c,"sign_test_p":p,
                     "selection_correct":sum(correct),"selection_syntax":sum(syntax),"selection_bot_loss":loss,
                     "clamped_codes":0,"changed_codes":changed,"changed_code_share":changed/4405760}
                records.append(rec)
                if b-c>=5 and p<0.1: candidates.append((b-c,p,loss,model,cfg,changed,correct,syntax))
    out=ROOT/"experiments/E039_loop_direction"; out.mkdir(parents=True,exist_ok=True)
    with (out/"selection_sweep.json").open("w") as f:
        json.dump({"measurement_label":"[host]","selection_rows":len(rows),"loop_positions":position_counts,
                   "direction_norms":{str(k):float(np.linalg.norm(v)) for k,v in directions.items()},
                   "baseline_selection_syntax_rows":sum(baseline_syntax),"configs":records},f,indent=2)
    with (out/"results.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=["variant","layers","alpha","width","b","c","net","sign_test_p",
                                                 "selection_correct_rows","selection_syntax_rows","selection_bot_loss",
                                                 "clamped_codes","changed_codes","changed_code_share","status","label"])
        writer.writeheader()
        for rec in records:
            cfg=rec["config"]
            writer.writerow({"variant":json.dumps(cfg,sort_keys=True),"layers":cfg["layers"],"alpha":cfg["alpha"],"width":cfg["width"],
                "b":rec.get("b",""),"c":rec.get("c",""),"net":rec.get("net",""),"sign_test_p":rec.get("sign_test_p",""),
                "selection_correct_rows":rec.get("selection_correct",""),"selection_syntax_rows":rec.get("selection_syntax",""),
                "selection_bot_loss":rec.get("selection_bot_loss",""),"clamped_codes":rec["clamped_codes"],
                "changed_codes":rec["changed_codes"],"changed_code_share":rec["changed_code_share"],
                "status":rec["status"],"label":"[host]"})
    if candidates:
        candidates.sort(key=lambda item:(-item[0],item[1],item[2]))
        _,p,loss,winner,cfg,changed,correct,syntax=candidates[0]
        winner.eval()
        # The 150-row arithmetic eval and old eval are touched once, for this winning config only.
        arithmetic=load_encoded_chat_jsonl(ROOT/"datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl",processor)
        arithmetic_metrics=evaluate_arithmetic_eval_metrics(winner,arithmetic,processor,device=device)
        old=(load_encoded_chat_jsonl(ROOT/"datasets/stage3_chat/eval/general_45tok.jsonl",processor)+
             load_encoded_chat_jsonl(ROOT/"datasets/stage3_chat/eval/name_recall_45tok.jsonl",processor)+
             load_encoded_chat_jsonl(ROOT/"datasets/stage3_chat/eval/calc_45tok.jsonl",processor))
        old_loss=evaluate_bot_token_loss(winner,old,seq_len=128,device=device)
        story=np.memmap(ROOT/"datasets/stage3_tok_v1/valid_tokens_uint16.bin",dtype="<u2",mode="r")
        story_loss=evaluate_story_validation_loss(winner,story,device=device)
        eval_result={"config":cfg,"selection_b_minus_c":sum(correct)-sum(baseline),"selection_sign_test_p":p,
                     "old_45_token_eval_loss":old_loss,"story_validation_loss":story_loss,
                     "arithmetic_eval_150":arithmetic_metrics["overall"],"changed_codes":changed,
                     "changed_code_share":changed/4405760,"syntax_gate":arithmetic_metrics["overall"]["calc_syntax_valid_rate"]>=0.98,
                     "old_loss_gate":old_loss<=3.858,"story_gate":story_loss<=4.239}
        (out/"winner_eval.json").write_text(json.dumps(eval_result,indent=2)+"\n")
        checkpoint=ROOT/"build/E039/loop_direction_edited.pt"; checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"model_state_dict":winner.state_dict()},checkpoint)
    else:
        (out/"winner_eval.json").write_text("{\"winner\": null, \"reason\": \"No config passed paired b-c and one-sided sign-test gates.\", \"measurement_label\": \"[host]\"}\n")
    print(f"[host] configs={len(records)} passing_configs={len(candidates)}")


if __name__=="__main__": main()
