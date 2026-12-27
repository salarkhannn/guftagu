"""Additional descriptive measures for the saved coursework outputs."""

import json
from pathlib import Path
from sacrebleu.metrics import CHRF
from evaluation import copied, read


def align(prompts, rows, run):
    indexed = {row["id"]: row for row in rows}
    if (
        not len(prompts)
        == len({p["id"] for p in prompts})
        == len(rows)
        == len(indexed)
        == 60
    ):
        raise ValueError("Expected 60 distinct prompts and responses")
    aligned = []
    for prompt in prompts:
        row = indexed.get(prompt["id"])
        if not row or row["run"] != run or any(row[k] != v for k, v in prompt.items()):
            raise ValueError(f"Unexpected response for {run} {prompt['id']}")
        aligned.append(row)
    return aligned


def main():
    prompts = read(Path("prompts.jsonl"))
    metric = CHRF(word_order=2)
    results = {}
    for label in ("base", "instruct", "D", "F", "Demo"):
        folder, run = ("demo-results", "F") if label == "Demo" else ("results", label)
        rows = align(prompts, read(Path(folder, run + ".jsonl")), run)
        result = {"copies_of_60": sum(copied(row) for row in rows)}
        for src, dst in (("ur", "en"), ("en", "ur")):
            pairs = [
                r
                for r in rows
                if r["task"] == "translation"
                and r["lang"] == src
                and r["target_lang"] == dst
            ]
            if len(pairs) != 10:
                raise ValueError(f"Expected 10 translations from {src}")
            score = metric.corpus_score(
                [r["answer"] for r in pairs], [[r["reference"] for r in pairs]]
            )
            result[f"{src}_to_{dst}"] = round(score.score, 3)
        results[label] = result
    print(
        json.dumps(
            {"signature": str(metric.get_signature()), "results": results}, indent=2
        )
    )


if __name__ == "__main__":
    main()
