"""Exploratory transfer of graph grading scores onto existing tied groups."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from augment import preserve
from experiment import evaluate
from grader import SCORER, digest, index, read, render, write


def transfer(a, b):
    def load(rows):
        out = {}
        for k, row in index(rows).items():
            if out.setdefault(k[:-1], row["value"]) != row["value"]:
                raise ValueError("Inconsistent rater values")
        return out

    x, y = load(a), load(b)
    if x.keys() != y.keys():
        raise ValueError("Different rows")
    groups = defaultdict(list)
    for k in x:
        groups[k[0], k[1], k[4]].append(k)
    pred = {}
    for block in groups.values():
        start = np.array([x[k] for k in block])
        target = np.array([y[k] for k in block])
        pred.update(zip(block, preserve(start, 0.5 * (target - start))))
    return render(a, pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=(2027, 73), required=True)
    a = p.parse_args()
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Scorer mismatch")
    d = Path(f"runs/transport{a.seed}")
    base = read(f"runs/aug{a.seed}/bilingual/prediction.jsonl")
    target = read(f"runs/cpu{a.seed}/pool-focus/prediction.jsonl")
    d.mkdir(exist_ok=False)
    write(d / "prediction.jsonl", transfer(base, target))
    evaluate("official_scorer.py", "private/ratings.jsonl", d)
