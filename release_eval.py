"""After locking selection, run the independent checks and any additional demo arm."""
import argparse
from pathlib import Path
from statistics import mean

import evaluation as ev
import pipeline as p
import refine


def selected():
    if Path("recovery/selection.json").exists():
        import recovery
        return recovery.selected()
    epoch = p.read(Path("refinement/winner.json"))["epoch"]
    return Path(f"refinement/epoch{epoch}") if epoch else Path("runs/F/adapter")


def probes():
    rows = []
    for line in Path("final-check.tsv").read_text().splitlines():
        group,context,expected = line.split("\t")
        rows.append(dict(group=group, turns=context.split("|"), expected=expected))
    for line in Path("conversations.tsv").read_text().splitlines():
        split,group,task,context,expected = line.split("\t")
        if split=="probe":
            rows.append(dict(group=group, turns=context.split("|"), expected=expected))
    refine.disjoint(refine.read("train")+refine.dataset()[1],rows)
    return rows


def main(action):
    import optimize
    adapter = selected()
    if action=="export":
        model,tok = optimize.load(adapter)
        out = Path("models/guftagu-v4")
        model.merge_and_unload().save_pretrained(out)
        tok.save_pretrained(out)
    elif action=="probe":
        rows = probes()
        for name,source in [("F",Path("runs/F/adapter")),("demo",adapter)]:
            model,tok = optimize.load(source)
            replies = refine.generate(model,tok,rows)
            p.save(Path(f"refinement/{name}-checks.json"),
                   [dict(r,actual=a) for r,a in zip(rows,replies,strict=True)])
            del model
    elif adapter != Path("runs/F/adapter"):
        ev.OUT = Path("demo-results")
        ev.OUT.mkdir(exist_ok=True)
        if action=="generate":
            p.RUNS = ev.OUT/"runs"
            for run,src in [("C80",Path("runs/C80/adapter")),("F",adapter)]:
                path = p.RUNS/run/"adapter"
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    path.symlink_to(src.resolve(),target_is_directory=True)
                if path.resolve()!=src.resolve():
                    raise ValueError("Stale demo adapter")
            ev.generate("F",8)
        elif action=="judge":
            answers = ev.complete("F.jsonl",ev.prompts("F"))
            ev.bind_judge(answers)
            done,todo = ev.pending("scores.jsonl",answers)
            if todo:
                judge = ev.Judge()
                ev.calibrate(judge)
                for r in todo:
                    grades = {k:judge.rate(r,k) for k in ev.RUBRIC}
                    done.append(dict(r,**grades,score=mean(grades.values()),
                                     target_ok=ev.target_ok(r),copied=ev.copied(r)))
                    ev.save("scores.jsonl",done)
            ev.save("summary.json",ev.metrics(done))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["export","probe","generate","judge"])
    main(parser.parse_args().action)
