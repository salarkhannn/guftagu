"""Run the four matched experiments in separate processes to release GPU memory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(script, *args):
    subprocess.run([sys.executable, "-u", script, *args], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "train", "evaluate", "judge"])
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--size", type=int, default=5_000_000)
    args = p.parse_args()

    def pipeline(action, name, *extra):
        run("pipeline.py", action, name, "--micro", str(args.micro), "--size", str(args.size), *extra)

    if args.stage == "pilot":
        pipeline("pilot", "C70", "--stop-at", "3")
        pipeline("pilot", "C70")
        pipeline("pilot", "D")
        c, d = [json.loads(Path(f"results/pilot-{name}_log.json").read_text()) for name in ("C70", "D")]
        hours = 2.5 * (args.size/c["rate"] + d["config"]["tokens"]/d["rate"]) / 3600
        print(f"Estimated training time including overhead: {hours:.2f} hours")
    elif args.stage == "train":
        pipeline("score", "base")
        for name in ("C70","C80"):
            pipeline("train", name)
            pipeline("score", name)
        run("pipeline.py", "select")
        for name in ("F","D"):
            pipeline("train", name)
            pipeline("score", name)
    elif args.stage == "evaluate":
        pipeline("score", "instruct")
        for name in ("base","instruct","F","D"):
            run("evaluation.py","generate","--run",name)
    else:
        run("evaluation.py","judge")
        run("evaluation.py","summarize")


if __name__ == "__main__":
    main()
