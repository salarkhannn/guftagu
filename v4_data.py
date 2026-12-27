"""Build a private conversation candidate from verified V3 samples, without training."""
from collections import Counter
import json
from pathlib import Path
import random
import shutil

import data
import hill
import pipeline
from evaluation import normalize

SOURCE = Path("private/v3")
OUT = Path("private/v4")
GROUPS = ("en", "ur", "roman")


def inventory():
    old, _ = data.conversations()
    parts = {"train": [dict(r, family="legacy-" + r["task"]) for r in old], "val": []}
    # Use only aligned, standalone content replies for follow-up language switches.
    followups = (
        (("Say that in Urdu script.", "Could you give the answer in Urdu letters?",
          "Please write that in Urdu, using its own script.", "Urdu script, please."),
         ("Could you repeat that in Roman Urdu?", "Write that in Urdu using English letters.",
          "Can I have the answer in Roman Urdu?", "Same reply in Roman Urdu please.")),
        (("یہی بات رومن اردو میں لکھیں۔", "اب اسے انگریزی حروف میں اردو میں لکھ دیں۔",
          "جواب رومن اردو میں چاہیے۔", "اسے رومن اردو میں کیسے لکھیں گے؟"),
         ("اپنا جواب انگریزی میں بتائیں۔", "اب یہی بات انگریزی میں کہیں۔",
          "اس کا انگریزی ترجمہ کر دیں۔", "انگریزی میں بھی لکھ دیں۔")),
        (("Ab yehi jawab English mein do.", "Is ka English tarjuma kar do.",
          "English mein bhi bata dein.", "Yeh baat angrezi mein kaise kahein ge?"),
         ("Isay Urdu rasm ul khat mein likhein.", "Ab Urdu huroof mein likho.",
          "Roman ke bajaye Urdu ki likhai mein jawab dein.", "Urdu script mein bhi likh do.")),
    )
    switch_index = 0
    for line in Path("dialogue.tsv").read_text().splitlines():
        split, family, task, *fields = line.split("\t")
        if len(fields) != 6 or not family or not task:
            raise ValueError(f"Bad dialogue row for {family}")
        switch = split == "train" and task in {"qa","writing","plan","support","clarify"}
        if switch:
            offset = 1 + switch_index % 2
            wording = (switch_index // 2) % 4
            switch_index += 1
        for i, group in enumerate(GROUPS):
            context, answer = fields[2*i:2*i+2]
            turns = context.split("|")
            parts[split].append(dict(group=group, family=family, task=task,
                                     lang="en" if group=="en" else "ur",
                                     prompt=turns[-1], turns=turns, answer=answer))
            if switch:
                request = followups[i][offset-1][wording]
                target = (i + offset) % len(GROUPS)
                parts[split].append(dict(group=group, family=family, task="switch",
                                         lang="en" if group=="en" else "ur",
                                         prompt=request, turns=[context,answer,request],
                                         answer=fields[2*target+1]))
    return parts["train"], parts["val"]


def validate(train, val, blocked):
    seen = set()
    families = set()
    users = set()
    for part in (val, train):
        current = set()
        for row in part:
            turns = row["turns"]
            pipeline.conversation_messages(turns)
            if not all(data.valid_pair(t, row["answer"]) for t in turns):
                raise ValueError("Malformed dialogue")
            key = tuple(map(normalize, turns))
            if key in seen or row["family"] in families:
                raise ValueError(f"Duplicate or shared family: {row['family']}")
            seen.add(key)
            for user in key[::2]:
                if not user or user in users or user in blocked:
                    raise ValueError(f"Shared or empty user turn: {user}")
                current.add(user)
        users.update(current)
        families.update(r["family"] for r in part)


def coverage(folder, tok, split, rows):
    tags = []
    original = pipeline.DATA
    pipeline.DATA = folder
    try:
        pairs = pipeline.examples(tok, split, tags)
    finally:
        pipeline.DATA = original
    if len(pairs) != len(rows):
        raise ValueError("Tokenizer dropped rows")
    labels = Counter()
    lookup = {}
    for row, pair, tag in zip(rows, pairs, tags, strict=True):
        lookup[id(pair)] = tag
        labels[row.get("group", "general")] += sum(v != -100 for v in pair[1])
    share = 1 - labels["general"]/labels.total()
    result = dict(rows=len(rows), labels=dict(labels), conversation_share=share,
                  history=sum(len(r.get("turns", []))==3 for r in rows))
    if split == "train":
        groups = pipeline.groups(pairs, True, tags)
        needed = {(g,"conversation") for g in GROUPS} | {("ur","translation"),("en","translation")}
        for group in groups:
            if not needed <= {lookup[id(p)] for p in group}:
                raise ValueError("Missing conversation or translation group in update")
        result["updates"] = len(groups)
        if share <= .02:
            raise ValueError(f"Insufficient conversation targets: {result}")
    return result


def build():
    from transformers import AutoTokenizer
    manifest = Path("evidence/v3/manifest.json")
    hashes = json.loads(manifest.read_text())["sha256"]
    for name, expected in hashes.items():
        path = SOURCE/name if name.startswith("prepared/") else Path(name)
        if data.digest(path) != expected:
            raise ValueError(f"Changed V3 input: {name}")
    train, val = inventory()
    _, probes = data.conversations()
    blocked = {normalize(r["prompt"]) for r in data.records(Path("prompts.jsonl"))}
    for r in probes + hill.rows("dev") + hill.rows("holdout"):
        blocked.update(map(normalize, r["turns"][::2]))
    prepared = OUT/"prepared"
    old = SOURCE/"prepared"
    base = {}
    for split in ("train", "val"):
        base[split] = [r for r in data.records(old/f"sft_{split}.jsonl") if "group" not in r]
        blocked.update(normalize(r["prompt"]) for r in base[split])
    validate(train, val, blocked)
    prepared.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("models/instruct", local_files_only=True)
    stats = {}
    for split, extra in (("train",train), ("val",val)):
        rows = base[split] + extra
        random.Random(pipeline.SEED).shuffle(rows)
        data.write_rows(prepared/f"sft_{split}.jsonl",rows)
        stats[split] = coverage(prepared,tok,split,rows)
    for path in old.iterdir():
        if path.name.startswith(("ur_", "en_")) or path.name=="assignment1.json":
            shutil.copyfile(path,prepared/path.name)
    inputs = [manifest,Path("dialogue.tsv"),Path("conversations.tsv"),Path("pipeline.py"),
              Path("v4_data.py"),Path("models/instruct/tokenizer.json")]
    info = dict(stats=stats, inputs={str(p):data.digest(p) for p in inputs},
                files={p.name:data.digest(p) for p in sorted(prepared.iterdir()) if p.name!="manifest.json"})
    pipeline.save(prepared/"manifest.json",info)
    print(stats)


if __name__ == "__main__":
    build()
