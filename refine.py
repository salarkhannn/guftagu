"""Continue the V4 F adapter and select on development prompts only."""
from pathlib import Path
from statistics import mean
import json
import random

import hill
import pipeline as p
from evaluation import copied, normalize

GROUPS = ("ur", "en", "roman", "general")
ROOT = Path("refinement")


def score(rows, answers):
    groups = {g: [] for g in GROUPS}
    for r, answer in zip(rows, answers, strict=True):
        out = normalize(answer)
        words = out.split()
        spans = [tuple(words[i:i+4]) for i in range(len(words)-3)]
        value = hill.similarity(out, normalize(r["answer"]))
        if len(set(spans)) < len(spans):
            value *= .5
        if copied(dict(prompt=r["turns"][-1], task=r["task"], reference=r["answer"], answer=answer)):
            value = 0.
        groups[r["group"]].append(value)
    if not all(groups.values()):
        raise ValueError("Every group requires data")
    metrics = {k:mean(v) for k,v in groups.items()}
    return dict(metrics, mean=mean(metrics.values()))


def better(metrics, best, baseline):
    return metrics["mean"] > best["mean"] and all(
        metrics[k] >= baseline[k]-.05 for k in GROUPS)


def disjoint(train, dev):
    def users(rows):
        return {normalize(t) for r in rows for t in r["turns"][::2]}
    if users(train) & users(dev):
        raise ValueError("Shared user turn")


def read(split):
    rows = []
    for line in Path(f"prepared/sft_{split}.jsonl").read_text().splitlines():
        r = json.loads(line)
        r.setdefault("turns",[r["prompt"]])
        rows.append(r)
    return rows


def dataset():
    train = read("train")
    dev = [r for r in read("val") if "group" in r]
    reserved = {normalize(t) for line in Path("conversations.tsv").read_text().splitlines()
                if line.startswith("probe\t") for t in line.split("\t")[3].split("|")[::2]}
    dev.extend(dict(r,group="general") for r in hill.rows("dev")
               if not any(normalize(t) in reserved for t in r["turns"][::2]))
    disjoint(train,dev)
    replay = [r for r in train if "group" not in r and len(r["answer"])<=240]
    rng = random.Random(42)
    selected = [r for r in train if "group" in r]
    for lang in ["ur","en"]:
        for translate,n in [(True,90),(False,60)]:
            pool = [r for r in replay if r["lang"]==lang and (r["task"]=="translation")==translate]
            selected.extend(rng.sample(pool,n))
    return selected,dev


def generate(model,tok,rows):
    import torch
    model.eval()
    answers = []
    for start in range(0,len(rows),8):
        inputs = [tok.apply_chat_template(hill.messages(r["turns"]), tokenize=False,
                                          add_generation_prompt=True) for r in rows[start:start+8]]
        x = tok(inputs,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**x,do_sample=False,max_new_tokens=80)
        answers.extend(tok.batch_decode(out[:,x.input_ids.shape[1]:],skip_special_tokens=True))
    return [a.strip() for a in answers]


def search():
    import torch
    import optimize
    from transformers import set_seed
    set_seed(42)
    train,dev = dataset()
    model,tok = optimize.load("runs/F/adapter",train=True)
    pairs = []
    for r in train:
        prefix = tok.apply_chat_template(hill.messages(r["turns"]),add_generation_prompt=True)
        pair = p.supervise(prefix,tok.encode(r["answer"],add_special_tokens=False),tok.pad_token_id,1024)
        if pair is None:
            raise ValueError("Unusable replay row")
        pairs.append(pair)
    batches = p.balanced_groups(pairs,[(r.get("group",r["lang"]),r["task"]) for r in train],24)
    ROOT.mkdir(exist_ok=False)
    optimize.ROOT = ROOT
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4)
    scaler = torch.amp.GradScaler("cuda",init_scale=128)
    stale = 0
    for epoch in range(7):
        if epoch:
            optimize.train_epoch(model,tok,optimizer,scaler,batches,epoch)
        answers = generate(model,tok,dev)
        metrics = score(dev,answers)
        if epoch==0:
            baseline = best = metrics
            winner = 0
        elif better(metrics,best,baseline):
            winner,best,stale = epoch,metrics,0
            model.save_pretrained(ROOT/f"epoch{epoch}")
        else:
            stale += 1
        result = dict(epoch=epoch,metrics=metrics,leader=winner,answers=answers)
        p.save(ROOT/f"dev{epoch}.json",result)
        print(epoch,metrics,"leader",winner,flush=True)
        if stale>=2:
            break
    p.save(ROOT/"winner.json",dict(epoch=winner,metrics=best))


if __name__=="__main__":
    search()
