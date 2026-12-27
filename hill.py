"""Fixed bilingual diagnostic. Scores are lexical similarities, not judge ratings."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from evaluation import copied, normalize


def rows(split):
    result = []
    for i, line in enumerate(Path(f"climb/{split}.tsv").read_text().splitlines()):
        task, lang, turns, answer = line.split("\t")
        result.append(dict(id=f"{split}-{i}", task=task, lang=lang, turns=turns.split("|"), answer=answer))
    return result


def sources(turns):
    return {normalize(" ".join(turns)), normalize(turns[0].split(":", 1)[-1])} - {""}


def isolate(left, right):
    shared = set().union(*(sources(t) for t in left)) & set().union(*(sources(t) for t in right))
    if shared:
        raise ValueError(f"Shared source: {sorted(shared)}")


def similarity(a, b):
    def grams(s, n):
        return Counter(s[i:i+n] for i in range(len(s)-n+1))
    values = []
    for n in range(1, min(6, len(a), len(b))+1):
        x, y = grams(a, n), grams(b, n)
        values.append(2 * (x & y).total() / (x.total() + y.total()))
    return mean(values) if values else 0.


def assess(data, answers):
    if len(data) != len(answers) or {r["id"] for r in data} != set(answers):
        raise ValueError("Require a unique answer for every prompt")
    scores = defaultdict(list)
    loops = script = 0
    for r in data:
        out = normalize(answers[r["id"]])
        letters = [c for c in out if c.isalpha()]
        matched = sum(("؀" <= c <= "ۿ" if r["lang"] == "ur" else c.isascii()) for c in letters) > len(letters)/2
        words = out.split()
        spans = [tuple(words[i:i+4]) for i in range(len(words)-3)]
        loop = len(set(spans)) != len(spans)
        loops += loop
        script += matched
        value = similarity(out, normalize(r["answer"])) * matched * (.5 if loop else 1)
        if not letters and any(c.isdigit() for c in r["answer"]):
            value = float(answers[r["id"]].strip() == r["answer"].strip())
        if copied(dict(task=r["task"], prompt=r["turns"][-1],
                       answer=answers[r["id"]], reference=r["answer"])):
            value = 0.
        for k in ("score", r["lang"], r["task"]):
            scores[k].append(value)
    return dict(loops=loops, script=script, **{k: mean(v) for k,v in scores.items()})


def improves(candidate, incumbent, baseline):
    return candidate["score"] > incumbent["score"] and all(
        candidate[k] >= v - (.05 if k in ("ur", "en") else .10)
        for k,v in baseline.items() if k not in ("score","loops","script"))


def messages(turns):
    return [dict(role="assistant" if i % 2 else "user", content=text) for i,text in enumerate(turns)]
