"""Run held-out conversational probes through the local demo with fixed history."""
import argparse
import json
from pathlib import Path

from data import conversations, digest
from demo import load_chat
from pipeline import conversation_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    _, probes = conversations()
    reply = load_chat(args.model)
    weights = digest(args.model / "model.safetensors")
    for row in probes:
        messages = conversation_messages(row["turns"])
        answer = ""
        for answer in reply(messages[:-1], messages[-1]["content"]):
            pass  # The demo yields the entire reply so far.
        print(json.dumps(dict(model=args.model.name, sha256=weights, group=row["group"],
                              task=row["task"], turns=row["turns"], expected=row["answer"],
                              actual=answer), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
