"""Frozen-data Qwen experiments. Run from the repository root."""
import argparse
from hashlib import sha256
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np

DATA = Path("prepared")
RESULTS = Path("results")
RUNS = Path("runs")
REVISIONS = {"base": "060db6499f32faf8b98477b0a26969ef7d8b9987",
             "instruct": "7ae557604adf67be50417f59c2c2f167def9a775"}
SEED = 42
CONTEXT = 1024


def choose(base_en, metrics):
    eligible = {r: v for r, v in metrics.items() if v[1] <= base_en * 1.05}
    if eligible:
        return min(eligible, key=lambda r: eligible[r])
    return min(metrics, key=lambda r: metrics[r][::-1])


def perplexity(parts):
    loss, count = zip(*parts)
    return math.exp(sum(loss) / sum(count))


def supervise(prefix, answer, eos, limit):
    if not answer or len(prefix) + len(answer) + 1 > limit:
        return None
    return prefix + answer + [eos], [-100] * len(prefix) + answer + [eos]


def mixed_blocks(urdu, english, percent, size):
    """Shuffle whole causal windows, never concatenate unrelated tails."""
    n = size * percent // 100
    if n > len(urdu) or size - n > len(english):
        raise ValueError("Insufficient training tokens")
    rows = []
    for stream in (urdu[:n], english[:size-n]):
        if len(stream) == 1:
            raise ValueError("A causal sequence requires at least two tokens")
        start = 0
        while start < len(stream):
            end = min(start + CONTEXT, len(stream))
            if end == len(stream) - 1:
                end -= 1
            chunk = stream[start:end]
            rows.append((chunk, chunk))
            start = end
    random.Random(SEED).shuffle(rows)
    return rows


def mix(urdu, english, percent, size):
    """Legacy flat mixture for accounting only. Training uses mixed_blocks directly."""
    n = size * percent // 100
    if n > len(urdu) or size - n > len(english):
        raise ValueError("Insufficient training tokens")
    width = min(CONTEXT, max(1, min(n, size - n) // 8))
    chunks = [stream[i:i+width] for stream in (urdu[:n], english[:size-n])
              for i in range(0, len(stream), width)]
    random.Random(SEED).shuffle(chunks)
    return np.concatenate(chunks)


def lr_factor(step, steps):
    warmup = math.ceil(steps * .03)
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1., (step - warmup) / max(1, steps - warmup))
    return .5 * (1 + math.cos(math.pi * progress))


def source(name):
    local = Path("models", name)
    if (local / "model.safetensors").exists():
        return str(local), {}
    repo = "Qwen/Qwen2.5-0.5B" + ("-Instruct" if name == "instruct" else "")
    return repo, {"revision": REVISIONS[name]}


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def load_model(run):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if device == "cuda" else torch.float32
    name, opts = source("instruct" if run == "instruct" else "base")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **opts).to(device)
    name, opts = source("instruct")
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left", **opts)
    adapters = []
    if run == "F":
        adapters.append(read(RESULTS / "selection.json")["selected"])
    if run not in REVISIONS:
        adapters.append(run)
    for adapter in adapters:
        model = PeftModel.from_pretrained(model, str(RUNS / adapter / "adapter")).merge_and_unload()
    model.generation_config.eos_token_id = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model.eval(), tokenizer


def conversation_messages(turns):
    if len(turns) not in (1, 3) or any(not t.strip() or "<|" in t for t in turns):
        raise ValueError("Invalid user/assistant context")
    return [{"role": "assistant" if i % 2 else "user", "content": t}
            for i, t in enumerate(turns)]


def examples(tok, split, tags=None):
    rows = []
    for line in (DATA / f"sft_{split}.jsonl").read_text().splitlines():
        obj = json.loads(line)
        turns = obj.get("turns", [obj["prompt"]])
        prefix = tok.apply_chat_template(conversation_messages(turns),
                                         tokenize=True, add_generation_prompt=True)
        answer = tok.encode(obj["answer"], add_special_tokens=False)
        # The frozen base already knows how to stop at endoftext. Padding is masked by position.
        pair = supervise(prefix, answer, tok.convert_tokens_to_ids("<|endoftext|>"), CONTEXT)
        if not pair and "turns" in obj:
            raise ValueError("Conversation exceeds context or has no answer")
        if pair:
            rows.append(pair)
            if tags is not None:
                # Older frozen files only include language and the translation wrapper.
                translated = obj["prompt"].startswith(("Translate into Urdu:", "انگریزی میں ترجمہ کریں:"))
                if "group" in obj:
                    tags.append((obj["group"], "conversation"))
                else:
                    tags.append((obj["lang"], obj.get("task", "translation" if translated else "other")))
    return rows


def plain(lang, split):
    return np.load(DATA / f"{lang}_{split}.npy").astype(np.int64)


def blocks(tokens):
    return [(x, x) for i in range(0, len(tokens), CONTEXT)
            if len(x := tokens[i:i+CONTEXT]) > 1]


def batch(rows, pad, device):
    import torch
    width = max(len(x) for x, _ in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    for i, (x,y) in enumerate(rows):
        ids[i,:len(x)] = torch.as_tensor(x)
        labels[i,:len(y)] = torch.as_tensor(y)
    # Right padding follows every scored position, so causal attention cannot see it.
    return ids.to(device), labels.to(device)


def loss_sum(model, ids, labels):
    import torch.nn.functional as F
    logits = model(input_ids=ids, use_cache=False).logits
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)).float(),
                           labels[:,1:].reshape(-1), reduction="sum")


def measure(model, rows, pad, micro):
    import torch
    model.eval()
    parts = []
    with torch.inference_mode():
        for i in range(0,len(rows),micro):
            ids, labels = batch(rows[i:i+micro], pad, model.device)
            parts.append((loss_sum(model, ids, labels).item(), (labels[:,1:] != -100).sum().item()))
    return perplexity(parts)


def score(run, micro):
    model, tok = load_model(run)
    metrics = {split:{lang:measure(model, blocks(plain(lang, split)), tok.pad_token_id, micro)
                      for lang in ("ur","en")} for split in ("val","test")}
    save(RESULTS / f"{run}_ppl.json", metrics)
    print(run, metrics, flush=True)


def select():
    dev = {r:read(RESULTS / f"{r}_ppl.json")["val"] for r in ("base","C70","C80")}
    winner = choose(dev["base"]["en"], {r:(dev[r]["ur"], dev[r]["en"]) for r in ("C70","C80")})
    save(RESULTS / "selection.json", {"selected":winner, "validation":dev,
                                       "retained":dev[winner]["en"] <= 1.05*dev["base"]["en"]})
    print(winner, dev)


def balanced_groups(rows, tags, count):
    strata = defaultdict(list)
    for tag, row in zip(tags if tags is not None else [None]*len(rows), rows, strict=True):
        strata[tag].append(row)
    result = [[] for _ in range(count)]
    sizes = [0] * count
    for bucket in strata.values():
        bucket.sort(key=lambda pair: len(pair[0]), reverse=True)
        for i in range(0, len(bucket), count):
            # One per update each pass, longest to the lightest update first.
            order = sorted(range(count), key=sizes.__getitem__)
            for j, row in zip(order, bucket[i:i+count]):
                result[j].append(row)
                sizes[j] += len(row[0])
    for group in result:
        group.sort(key=lambda pair: len(pair[0]))
    random.Random(SEED).shuffle(result)
    return result


def groups(rows, sft, tags=None):
    if sft:
        count = max(1, round(sum(len(x) for x, _ in rows) / 16384))
        return balanced_groups(rows, tags, count)
    result, group, size = [], [], 0
    for row in rows:
        group.append(row)
        size += len(row[0])
        if size >= 16384:
            result.append(group)
            group, size = [], 0
    if group:
        result.append(group)
    return result


def train(run, size, micro, pilot=False, stop_at=None):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import set_seed
    sft = run in ("D","F")
    start = read(RESULTS / "selection.json")["selected"] if run == "F" else "base"
    dest = RUNS / (f"pilot-{run}" if pilot else run)
    dest.mkdir(parents=True,exist_ok=True)
    set_seed(SEED)
    model, tok = load_model(start)
    lr = 2e-4 if sft else 1e-4
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    tags = []
    if sft:
        rows = examples(tok, "train", tags)
        dev = examples(tok, "val")
    else:
        rows = mixed_blocks(plain("ur","train"), plain("en","train"), int(run[1:]), size)
        dev = blocks(plain("ur","val")[:8192]) + blocks(plain("en","val")[:8192])
    steps = groups(rows, sft, tags)
    if pilot:
        steps = steps[:13]
    if not steps or not dev:
        raise ValueError("No usable training or validation pairs")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: lr_factor(i, len(steps)))
    gpu = model.device.type == "cuda"
    dtype = model.get_input_embeddings().weight.dtype
    scaler = torch.amp.GradScaler("cuda", enabled=gpu and dtype==torch.float16, init_scale=256)
    paths = list(DATA.glob("sft_*.jsonl" if sft else "*.npy")) + [Path(__file__)]
    if start != "base":
        paths.append(RUNS/start/"adapter/adapter_model.safetensors")
    config = dict(run=run, parent=start, seed=SEED, micro=micro, tokens=sum(len(x) for x,_ in rows),
                  examples=len(rows), lr=lr, steps=len(steps), dtype=str(dtype),
                  hardware=torch.cuda.get_device_name() if gpu else "cpu",
                  revisions=REVISIONS, hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths})
    print(config, flush=True)
    check = dest / "checkpoint.pt"
    history = []
    if check.exists():
        state = torch.load(check, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint inputs or settings changed")
        set_peft_model_state_dict(model, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu"])
        if gpu:
            torch.cuda.set_rng_state(state["gpu"])
        history = state["history"]
        del state
        print("Resuming at", len(history), flush=True)
    last_save = time.monotonic()
    for step, group in enumerate(steps,1):
        if step <= len(history):
            continue
        model.train()
        t0 = time.monotonic()
        count = sum(sum(v != -100 for v in y[1:]) if sft else len(y)-1 for _,y in group)
        optimizer.zero_grad(set_to_none=True)
        total = 0
        # Length-bucketed SFT batches fit more short prompts at a fixed memory budget.
        end = len(group)
        while end:
            batch_size = max(1, micro * 768 // len(group[end-1][0])) if sft else micro
            start_idx = max(0, end - batch_size)
            ids, labels = batch(group[start_idx:end],tok.pad_token_id,model.device)
            end = start_idx
            with torch.autocast("cuda",dtype=dtype,enabled=gpu):
                loss = loss_sum(model, ids, labels) / count
            scaler.scale(loss).backward()
            total = total + loss.detach()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        applied_lr = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        log = dict(step=step,loss=total.item(),grad=norm.item(),tokens=sum(len(x) for x,_ in group),
                   seconds=time.monotonic()-t0,lr=applied_lr, supervised_tokens=count)
        if step == len(steps) or (not pilot and step % math.ceil(len(steps)/10)==0):
            log["dev_loss"] = math.log(measure(model,dev,tok.pad_token_id,micro))
        history.append(log)
        print(run, json.dumps(log), flush=True)
        if step == stop_at or step == len(steps) or time.monotonic()-last_save >= 600:
            tmp = dest / "checkpoint.tmp"
            torch.save(dict(config=config,weights=get_peft_model_state_dict(model),
                            optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(),history=history,cpu=torch.get_rng_state(),
                            gpu=torch.cuda.get_rng_state() if gpu else None),tmp)
            tmp.replace(check)
            last_save = time.monotonic()
            if step == stop_at and step != len(steps):
                return
    model.save_pretrained(dest/"adapter")
    timed = history[3:] or history
    rate = sum(x["tokens"] for x in timed)/sum(x["seconds"] for x in timed)
    save(RESULTS / f"{dest.name}_log.json",dict(config=config,history=history,rate=rate,
         peak_bytes=torch.cuda.max_memory_allocated() if gpu else None))
    print(dest, "tokens/sec",rate,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","pilot","score","select","export"])
    parser.add_argument("run",nargs="?",choices=["base","instruct","C70","C80","D","F"])
    parser.add_argument("--size",type=int,default=5_000_000)
    parser.add_argument("--micro",type=int,default=2)
    parser.add_argument("--stop-at",type=int)
    args = parser.parse_args()
    if args.action == "select":
        select()
    elif not args.run:
        parser.error("run required")
    elif args.action == "score":
        score(args.run,args.micro)
    elif args.action == "export":
        model, tok = load_model(args.run)
        out = Path("models") / f"merged-{args.run}"
        model.save_pretrained(out)
        tok.save_pretrained(out)
    elif args.run in REVISIONS:
        parser.error("Cannot train a baseline")
    else:
        train(args.run,args.size,args.micro,args.action=="pilot",args.stop_at)
