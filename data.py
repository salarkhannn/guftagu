"""Rebuild frozen training samples from private Assignment 1 text and pinned public data."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from tempfile import TemporaryFile, NamedTemporaryFile
from pathlib import Path
import random
import re
import unicodedata

PRIVATE = Path("private")
OUT = Path("prepared")
END = "<|endoftext|>"
EXPECTED = json.loads((Path(__file__).parent / "evidence/assignment1.json").read_text())
WIKI = "wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en"
DOLLY = "databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"
URDU = "large-traversaal/urdu-instruct/resolve/ef3bd1c37d13702335f57801d459f8c3818152c7/data/train-00000-of-00001.parquet"
BASE = "https://huggingface.co/datasets/"


def documents(lines):
    parts = []
    for line in lines:
        if line.endswith(END + "\n"):
            yield "".join(parts) + line[:-len(END) - 1]
            parts.clear()
        else:
            parts.append(line)
    if parts:
        raise ValueError("Unterminated Assignment 1 document")


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verify():
    stats = {}
    for split, expected in EXPECTED.items():
        path = PRIVATE / f"{split}.txt"
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Wrong size for {path}")
        with path.open(encoding="utf8") as f:
            n = sum(1 for _ in documents(f))
        if n != expected["documents"]:
            raise ValueError(f"Wrong document count for {path}: {n}")
        if digest(path) != expected["sha256"]:
            raise ValueError(f"Wrong SHA-256 for {path}")
        stats[split] = expected
    (OUT / "assignment1.json").write_text(json.dumps(stats, indent=2))


def download(source):
    import requests
    path = PRIVATE / Path(source).name
    if not path.exists():
        with requests.get(BASE + source, timeout=120) as r:
            r.raise_for_status()
            path.write_bytes(r.content)
    return path


def wiki_sample(shard):
    """Read only initial parquet row groups using HTTP byte ranges."""
    import pyarrow.parquet as pq
    import requests

    source = f"{WIKI}/train-{shard:05d}-of-00041.parquet"
    cache = PRIVATE / f"wiki-{shard}.jsonl"
    if cache.exists():
        return cache

    def read_range(spec):
        r = requests.get(BASE + source, headers={"Range": "bytes=" + spec}, timeout=120)
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError("Wikipedia host must support HTTP ranges")
        return r.content, int(r.headers["Content-Range"].split("/")[-1])

    tail, size = read_range("-1048576")
    # Sparse temporary file retains original parquet offsets without fetching the entire shard.
    with TemporaryFile(dir=PRIVATE) as tmp:
        tmp.seek(size - len(tail))
        tmp.write(tail)
        tmp.flush()
        pf = pq.ParquetFile(tmp)
        n = min(2, pf.num_row_groups)
        columns = [pf.metadata.row_group(i).column(j) for i in range(n)
                   for j in range(pf.metadata.num_columns)]
        end = max((c.dictionary_page_offset or c.data_page_offset) + c.total_compressed_size for c in columns)
        prefix, _ = read_range(f"0-{end - 1}")
        tmp.seek(0)
        tmp.write(prefix)
        tmp.flush()
        rows = pq.ParquetFile(tmp).read_row_groups(range(n)).to_pylist()
    with NamedTemporaryFile("w", dir=PRIVATE, delete=False) as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    Path(f.name).replace(cache)
    return cache


def fetch():
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(wiki_sample, [5, 16, 28, 36]))
    download(DOLLY)
    download(URDU)


class Overlap:
    """Screen for normalized duplicates and shared passages via 12-word anchors."""
    def __init__(self):
        self.keys = set()

    @staticmethod
    def keys_for(text):
        words = re.findall(r"\w+", text.casefold())
        if len(words) < 12:
            yield hash(tuple(words))
        for i in range(0, len(words) - 11):
            yield hash(tuple(words[i:i + 12]))

    def add(self, text):
        self.keys.update(self.keys_for(text))

    def matches(self, text):
        return any(x in self.keys for x in self.keys_for(text))


def records(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def clean(text):
    return " ".join(unicodedata.normalize("NFC", re.sub("<[^>]+>", " ", text)).split())


def language(text):
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 2:
        return None
    ur = sum("؀" <= c <= "ۿ" for c in letters) / len(letters)
    if ur > .65:
        return "ur"
    if sum(c.isascii() for c in letters) / len(letters) > .8:
        return "en"
    return None


def write_rows(path, rows):
    with path.open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def valid_pair(prompt, answer):
    return (bool(prompt.strip() and answer.strip())
            and "�" not in prompt + answer and "<|" not in prompt + answer)


def reserve_pair(index, prompt, answer, held_out):
    index.add(prompt)
    # Distinct training questions may legitimately share a short answer.
    if held_out or len(re.findall(r"\w+", answer)) >= 12:
        index.add(answer)


def conversations(path=Path("conversations.tsv")):
    """Explicit language/script metadata for original examples and separate probes."""
    splits = {"train": [], "probe": []}
    seen = Overlap()
    for i, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        split, group, task, context, answer = line.split("\t")
        turns = context.split("|")
        if (split not in splits or group not in ("en", "ur", "roman") or not task
                or len(turns) not in (1, 3) or any(not valid_pair(t, answer) for t in turns)):
            raise ValueError(f"Invalid conversation at line {i}")
        for user in turns[::2]:
            if seen.matches(user):
                raise ValueError(f"Repeated user turn at line {i}")
            seen.add(user)
        splits[split].append(dict(group=group, lang="en" if group=="en" else "ur",
                                  task=task, turns=turns, prompt=turns[-1], answer=answer))
    return splits["train"], splits["probe"]


def instructions(tok, index, rng, supplement):
    import pyarrow.parquet as pq
    buckets = defaultdict(list)
    data = pq.read_table(download(URDU)).to_pylist() + list(records(download(DOLLY)))
    rng.shuffle(data)
    for row in data:
        prompt = row["instruction"].strip()
        answer = (row["output"] if "output" in row else row["response"]).strip()
        category = row["category"]
        lang = "ur" if "output" in row else "en"
        if category == "translation":
            # Reword the wrapper in the language of the source text.
            match = re.search(r"""[:：]\s*['"‘“](.+)['"’”]\s*$""", prompt)
            if not match:
                continue
            source = match[1].strip()
            lang = language(source)
            if lang == "ur" and language(answer) == "en":
                prompt = "انگریزی میں ترجمہ کریں: " + source
            elif lang == "en" and language(answer) == "ur":
                prompt = "Translate into Urdu: " + source
            else:
                continue
        elif language(prompt) != lang or (language(answer) != lang and not answer.isdecimal()):
            continue
        if row.get("context"):
            prompt += "\n\n" + row["context"].strip()
        if not valid_pair(prompt, answer):
            continue
        buckets[lang, category].append(dict(prompt=prompt, answer=answer, lang=lang, task=category))
    # Reserve both languages' validation prompts and answers before training.
    for split, limit in (("val", 100), ("train", 2000)):
        examples = []
        for lang in ("ur", "en"):
            groups = {k: v for (l, k), v in sorted(buckets.items()) if l == lang}
            selected = []
            while len(selected) < limit:
                if not any(groups.values()):
                    raise ValueError(f"Insufficient {lang} instruction pairs")
                for rows in groups.values():
                    if not rows or len(selected) == limit:
                        continue
                    pair = rows.pop()
                    prompt, answer = pair["prompt"], pair["answer"]
                    if index.matches(prompt) or index.matches(answer):
                        continue
                    if len(tok.encode(prompt + "\n" + answer).ids) > 940:
                        continue
                    reserve_pair(index, prompt, answer, split == "val")
                    selected.append(pair)
            print(split, lang, Counter(r["task"] for r in selected), flush=True)
            examples.extend(selected)
        if split == "train":
            examples.extend(supplement)
        rng.shuffle(examples)
        write_rows(OUT / f"sft_{split}.jsonl", examples)


def urdu(split):
    path = PRIVATE / f"{split}.txt"
    with path.open(encoding="utf8") as f:
        for text in documents(f):
            yield text, {}


def english(rng):
    parts = defaultdict(list)
    for shard in [5, 16, 28, 36]:
        rows = list(records(wiki_sample(shard)))
        rng.shuffle(rows)
        for i, row in enumerate(rows):
            split = "val" if i % 20 == 0 else "test" if i % 20 == 1 else "train"
            parts[split].append((row["text"], {"id": row["id"], "url": row["url"]}))
    for rows in parts.values():
        rng.shuffle(rows)
    return parts


def sample(tok, index, lang, split, source, budget):
    import numpy as np
    ids, chosen = [], []
    stats = Counter()
    eos = tok.token_to_id(END)
    for raw, meta in source:
        text = clean(raw)
        if "�" in raw or "<|" in raw or len(text) < 160 or language(text) != lang:
            stats["filtered"] += 1
            continue
        if "ریاستہائے متحدہ امریکا کا ایک" in text:
            stats["template"] += 1
            continue
        if index.matches(text):
            stats["overlap"] += 1
            continue
        index.add(text)
        tokens = tok.encode(text, add_special_tokens=False).ids
        ids.extend(tokens)
        ids.append(eos)
        chosen.append(dict(meta, sha256=sha256(text.encode()).hexdigest(), tokens=len(tokens)+1))
        if len(ids) >= budget:
            break
    if len(ids) < budget:
        raise ValueError(f"{lang}_{split} only has {len(ids)} usable tokens")
    stem = OUT / f"{lang}_{split}"
    np.save(stem, np.asarray(ids, dtype=np.int32))
    write_rows(stem.with_suffix(".jsonl"), chosen)
    stats.update(tokens=len(ids), documents=len(chosen))
    print(stem, stats, flush=True)
    return stats


def prepare():
    from tokenizers import Tokenizer
    tokenizer = Path("models/base/tokenizer.json")
    tok = Tokenizer.from_file(str(tokenizer))
    rng = random.Random(42)
    index = Overlap()
    for item in records(Path("prompts.jsonl")):
        index.add(item["prompt"])
        index.add(item["reference"])
        index.add(item["prompt"].split(": ")[-1])
    supplement, probes = conversations()
    for row in probes + supplement:
        for user in row["turns"][::2]:
            if index.matches(user):
                raise ValueError("Conversation overlaps benchmark or another user turn")
            index.add(user)
    for row in supplement:
        for text in row["turns"][1::2] + [row["answer"]]:
            if len(text.split()) >= 12:
                index.add(text)
    stats = {}
    # Reserve held-out content before selecting training passages.
    for split in ["test", "val"]:
        stats["ur_" + split] = sample(tok, index, "ur", split, urdu(split), 50000)
        for text, _ in urdu(split):
            index.add(text)
    en = english(rng)
    for split in ["test", "val"]:
        stats["en_" + split] = sample(tok, index, "en", split, en[split], 50000)
        for text, _ in en[split]:
            index.add(text)
    instructions(tok, index, rng, supplement)
    stats["ur_train"] = sample(tok, index, "ur", "train", urdu("train"), 4400000)
    stats["en_train"] = sample(tok, index, "en", "train", en["train"], 1650000)
    files = sorted(OUT.glob("*.npy")) + sorted(OUT.glob("*.jsonl")) + [Path("prompts.jsonl"), Path("conversations.tsv"), tokenizer]
    manifest = dict(seed=42, sources=[WIKI, URDU, DOLLY], stats=stats,
                    sha256={str(path): digest(path) for path in files})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("all", "verify", "prepare"), nargs="?", default="all")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True, mode=0o700)
    verify()
    if args.stage != "verify":
        fetch()
        prepare()
