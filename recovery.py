"""Small separate conversation experiment after the controlled comparison."""
import argparse
import json
from pathlib import Path
import random

from evaluation import normalize
import hill
import pipeline as p
import refine

GROUPS = ("ur","roman","en")
ROOT = Path("recovery")


def improves(new, best, base):
    for counts in (new,best,base):
        if len(counts)!=3 or any(not 0<=v<=4 for v in counts):
            raise ValueError("Expected three groups of four judgments")
    return sum(new)>sum(best) and all(a>=b for a,b in zip(new,base))


def probes(split):
    rows = []
    for line in Path("extra-probes.tsv").read_text().splitlines():
        part,g,q,a = line.split("\t")
        if part==split:
            rows.append(dict(group=g,turns=[q],answer=a))
    return rows


def reserved():
    rows = probes("dev")+probes("test")+hill.rows("dev")+hill.rows("holdout")
    for path in ("conversations.tsv","final-check.tsv"):
        for line in Path(path).read_text().splitlines():
            rows.append(dict(turns=line.split("\t")[-2].split("|")))
    for line in Path("prompts.jsonl").read_text().splitlines():
        rows.append(dict(turns=[json.loads(line)["prompt"]]))
    for line in Path("dialogue.tsv").read_text().splitlines():
        rows.extend(dict(turns=t.split("|")) for t in line.split("\t")[3::2])
    return {normalize(t) for r in rows for t in r["turns"][::2]}


def check(rows):
    blocked = reserved()
    for r in rows:
        if any(normalize(t) in blocked for t in r["turns"][::2]):
            raise ValueError("Reserved user prompt")


def authored():
    rows = []
    used = reserved()
    def add(text,answer,task):
        key = normalize(text)
        if key not in used:
            rows.append(dict(group=g,task=task,turns=[text],prompt=text,answer=answer))
            used.add(key)
    for g,d in p.read(Path("chat-patterns.json")).items():
        for i,hello in enumerate(d["hello"]):
            for topic,answers in [("health","replies"),("ask","invite")]:
                for j,request in enumerate(d[topic]):
                    q = hello + ("، " if g=="ur" else ", ") + request + ("؟" if g=="ur" else "?")
                    reply = d[answers][(i+j)%len(d[answers])]
                    if hello.startswith(("سلام","السلام")):
                        reply = "وعلیکم السلام! " + reply
                    elif hello.lower().startswith(("salam","salaam","aoa","assalam")):
                        reply = "Wa alaikum assalam! " + reply
                    add(q,reply,topic)
        for i,name in enumerate(d["names"]):
            for j,city in enumerate(d["cities"]):
                for topic in ("age","place"):
                    values = dict(name=name,city=city,n=5+(i*7+j)%30)
                    add(d[topic].format(**values),d[topic+"_reply"].format(**values),topic)
    return rows


def train(extra=False):
    import torch
    import optimize
    from transformers import set_seed
    set_seed(42)
    if extra:
        select()
        if p.read(ROOT/"selection.json")["best"]==0:
            raise ValueError("Two misses, stop training")
        (ROOT/"selection.json").unlink()
    model,tok = optimize.load("recovery/pass2" if extra else "refinement/epoch4",train=True)
    rows = authored()
    check(rows)
    replay,_ = refine.dataset()
    rows.extend(random.Random(42).sample(replay,300))
    refine.disjoint(rows,probes("dev")+probes("test")+refine.read("val"))
    pairs = []
    for r in rows:
        prefix = tok.apply_chat_template(hill.messages(r["turns"]),add_generation_prompt=True)
        pair = p.supervise(prefix,tok.encode(r["answer"],add_special_tokens=False),tok.pad_token_id,1024)
        if pair is None:
            raise ValueError("Context limit")
        pairs.append(pair)
    batches = p.balanced_groups(pairs,[(r.get("group",r.get("lang")),r["task"]) for r in rows],40)
    ROOT.mkdir(exist_ok=extra)
    optimize.ROOT = ROOT
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=8e-5)
    scaler = torch.amp.GradScaler("cuda",init_scale=128)
    print(len(rows),"examples",flush=True)
    for i in ([3] if extra else range(3)):
        if i:
            optimize.train_epoch(model,tok,optimizer,scaler,batches,i)
            model.save_pretrained(ROOT/f"pass{i}")
        replies = refine.generate(model,tok,probes("dev"))
        p.save(ROOT/f"dev{i}.json",replies)
        print(i,replies,flush=True)


def select():
    grades = p.read(ROOT/"grades.json")
    best = 0
    counts = []
    for i,marks in enumerate(grades):
        if len(marks)!=12 or set(marks)-{"0","1"}:
            raise ValueError("Expected a binary judgment per development reply")
        counts.append([marks[j:j+4].count("1") for j in (0,4,8)])
        if improves(counts[i],counts[best],counts[0]):
            best=i
        if i-best>=2:
            break
    if len(counts)<3:
        raise ValueError("Incomplete development review")
    p.save(ROOT/"selection.json",dict(best=best,counts=counts))


def selected():
    i=p.read(ROOT/"selection.json")["best"]
    return ROOT/f"pass{i}" if i else Path("refinement/epoch4")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","extra","select","test"])
    action=parser.parse_args().action
    if action in ("train","extra"):
        train(action=="extra")
    elif action=="select":
        select()
    else:
        import optimize
        import release_eval
        model,tok=optimize.load(selected())
        rows=probes("test")+release_eval.probes()[18:]
        replies=refine.generate(model,tok,rows)
        p.save(ROOT/"checks.json",[dict(r,actual=a) for r,a in zip(rows,replies,strict=True)])
