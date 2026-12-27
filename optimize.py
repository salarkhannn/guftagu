"""Continue the SFT adapter over the frozen selected CPT model. Run in a fresh workspace."""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from hill import assess, improves, messages, rows
from pipeline import balanced_groups, batch, loss_sum, save, source, supervise

ROOT = Path("climb")
PLAIN = dict(repetition_penalty=1.0, no_repeat_ngram_size=0)
GUARD = dict(repetition_penalty=1.10, no_repeat_ngram_size=4)


def load(adapter, train=False, blend=0.):
    gpu = torch.cuda.is_available()
    name, opts = source("base")
    base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if gpu else torch.float32, **opts)
    base = base.to("cuda" if gpu else "cpu")
    if blend:
        other, params = source("instruct")
        instruct = AutoModelForCausalLM.from_pretrained(other, dtype=base.dtype, **params).to(base.device)
        with torch.no_grad():
            for (k,v),(k2,v2) in zip(base.named_parameters(),instruct.named_parameters(),strict=True):
                if k!=k2 or v.shape!=v2.shape:
                    raise ValueError("Incompatible interpolation weights")
                v.lerp_(v2,blend)
        del instruct
    cpt = Path("cpt") if Path("cpt").exists() else Path("runs/C80/adapter")
    model = PeftModel.from_pretrained(base, cpt).merge_and_unload()
    model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    name, opts = source("instruct")
    tok = AutoTokenizer.from_pretrained(name, padding_side="left", **opts)
    model.generation_config.eos_token_id = [tok.eos_token_id, tok.pad_token_id]
    model.generation_config.pad_token_id = tok.pad_token_id
    return model, tok


@torch.inference_mode()
def evaluate(model, tok, split, recipe, filename):
    data = rows(split)
    model.eval()
    answers = {}
    for pos in range(0,len(data),12):
        chunk = data[pos:pos+12]
        prompts = [tok.apply_chat_template(messages(r["turns"]),tokenize=False,add_generation_prompt=True) for r in chunk]
        inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False, **recipe)
        for r,tokens in zip(chunk,out[:,inputs.input_ids.shape[1]:],strict=True):
            answers[r["id"]] = tok.decode(tokens, skip_special_tokens=True).strip()
    metrics = assess(data, answers)
    save(ROOT/f"{filename}.json", dict(metrics=metrics, recipe=recipe, answers=answers))
    print(filename, metrics, flush=True)
    return metrics


def train_epoch(model, tok, optimizer, scaler, batches, epoch):
    model.train()
    groups = list(batches)
    random.Random(42+epoch).shuffle(groups)
    losses = []
    for step,group in enumerate(groups,1):
        optimizer.zero_grad(set_to_none=True)
        count = sum(sum(t != -100 for t in y) for _,y in group)
        size = max(1, 1600 // max(len(x) for x,_ in group))
        total = 0
        for i in range(0,len(group),size):
            ids, labels = batch(group[i:i+size],tok.pad_token_id,model.device)
            with torch.autocast("cuda",dtype=torch.float16):
                loss = loss_sum(model, ids, labels) / count
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(total))
        if step % 20 == 0:
            print(epoch, step, sum(losses[-20:])/20, flush=True)
    save(ROOT/f"epoch{epoch}-loss.json", losses)


def restart():
    set_seed(42)
    prior = json.loads((ROOT/"winner.json").read_text())
    if prior["name"]!="baseline" or (ROOT/"round3.json").exists():
        raise ValueError("Expected the first plateau")
    save(ROOT/"first-winner.json",prior)
    best = baseline = json.loads((ROOT/"baseline.json").read_text())["metrics"]
    winner = prior
    model,tok = load("sft",True)
    batches = training_groups(tok,"balanced")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5)
    scaler = torch.amp.GradScaler("cuda",init_scale=128)
    stale = 0
    for i in (3,4,5,6):
        if i in (3,5):
            train_epoch(model,tok,optimizer,scaler,batches,i)
            model.save_pretrained(ROOT/f"pass{i}")
        adapter = f"climb/pass{i if i%2 else i-1}"
        blend = .60 if i%2==0 else 0.
        if blend:
            candidate,_ = load(adapter,blend=blend)
        else:
            candidate = model
        name = f"round{i}"
        result = evaluate(candidate,tok,"dev",PLAIN,name)
        del candidate
        if improves(result,best,baseline):
            best,stale = result,0
            winner = dict(name=name,recipe=PLAIN,adapter=adapter,blend=blend)
        else:
            stale += 1
        print("Leader",winner["name"],"stale",stale,flush=True)
        if stale>=2:
            break
    save(ROOT/"winner.json",winner)


def training_groups(tok,stem):

    data = [json.loads(line) for line in Path(f"private/hill/{stem}.jsonl").read_text().splitlines()]
    pairs = []
    for row in data:
        prefix = tok.apply_chat_template(messages(row["turns"]), add_generation_prompt=True)
        pair = supervise(prefix,tok.encode(row["answer"], add_special_tokens=False),tok.pad_token_id,512)
        if pair is None:
            raise ValueError("Invalid training pair")
        pairs.append(pair)
    tags = [(r["task"], r["lang"]) for r in data]
    print("Examples and input tokens",len(pairs),sum(len(p[0]) for p in pairs),flush=True)
    return balanced_groups(pairs, tags, (len(pairs)+31)//32)


def search():
    set_seed(42)
    if (ROOT/"winner.json").exists():
        raise ValueError("Use a new directory for each search")
    model,tok = load("sft",True)
    batches = training_groups(tok,"pairs")
    best = baseline = evaluate(model,tok,"dev",PLAIN,"baseline")
    winner = dict(name="baseline", recipe=PLAIN, adapter="sft")
    stale = 0
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler("cuda",init_scale=128)
    for i in range(1,7):
        recipe = GUARD if i==1 else winner["recipe"]
        name = f"round{i}"
        if i>1:
            if i>=4:
                optimizer.param_groups[0]["lr"] *= .5
            train_epoch(model,tok,optimizer,scaler,batches,i-1)
        result = evaluate(model,tok,"dev",recipe,name)
        if improves(result,best,baseline):
            best,stale = result,0
            adapter = "sft" if i==1 else f"climb/{name}"
            if i>1:
                model.save_pretrained(adapter)
            winner = dict(name=name, recipe=recipe, adapter=adapter)
        else:
            stale += 1
        print("Leader",winner["name"],"stale",stale,flush=True)
        if stale>=2:
            break
    save(ROOT/"winner.json",winner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["search","restart","confirm","export"])
    action = parser.parse_args().action
    if action=="restart":
        restart()
        return
    if action=="search":
        search()
        return
    winner = json.loads((ROOT/"winner.json").read_text())
    if action=="confirm":
        if (ROOT/"holdout-baseline.json").exists():
            raise ValueError("Holdout already opened")
        model,tok = load("sft")
        baseline = evaluate(model,tok,"holdout",PLAIN,"holdout-baseline")
        del model
        model,tok = load(winner["adapter"],blend=winner.get("blend",0.))
        result = evaluate(model,tok,"holdout",winner["recipe"],"holdout-winner")
        print("Clears guards", improves(result,baseline,baseline))
    else:
        model,tok = load(winner["adapter"],blend=winner.get("blend",0.))
        merged = model.merge_and_unload()
        merged.generation_config.update(**winner["recipe"])
        merged.save_pretrained("models/guftagu-v2")
        tok.save_pretrained("models/guftagu-v2")


if __name__=="__main__":
    main()
