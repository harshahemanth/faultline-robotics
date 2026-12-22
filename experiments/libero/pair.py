"""Rerun the two frozen ACT checkpoints on matched LIBERO starts."""

import argparse
import json
from pathlib import Path

from compare import WEIGHTS, compare, read_episode
from design import SPLITS

HERE = Path(__file__).resolve().parent


def evaluate(output, actor_factory, index=None):
    from state import rollout, task_files

    task, starts = task_files()
    indices = SPLITS["paired"] if index is None else (index,)
    output.mkdir(parents=True, exist_ok=True)
    for label in WEIGHTS:
        actor = actor_factory(HERE / "checkpoints" / label)
        if actor.metadata["weights_sha256"] != WEIGHTS[label]:
            raise ValueError(f"Unexpected checkpoint {label}")
        for i in indices:
            path = output / label / f"reset-{i:02d}"
            rollout(actor, i, starts[i], task, path, "paired")

    if index is not None:
        records = [
            read_episode(output / label / f"reset-{index:02d}", index, label)
            for label in WEIGHTS
        ]
        if records[0][:2] != records[1][:2]:
            raise ValueError("Unmatched initial states or runtime")
        print(f"Verified matched start {index}. No aggregate for a single pair.")
        return

    result = compare(output / "A", output / "B")
    with (output / "comparison.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    if result["incomplete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, choices=SPLITS["paired"])
    args = parser.parse_args()
    from act import Actor

    evaluate(args.output, Actor, args.index)
