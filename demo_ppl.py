"""Score the demo after release_eval.py generate has bound its adapters."""
from pathlib import Path
import pipeline as p
import release_eval

out = Path("demo-results")
p.RUNS = out / "runs"
assert (p.RUNS / "F/adapter").samefile(release_eval.selected())
assert (p.RUNS / "C80/adapter").samefile("runs/C80/adapter")
p.RESULTS = out
p.save(out / "selection.json", p.read(Path("results/selection.json")))
p.score("F", 2)
