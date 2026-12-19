"""Predefined small blinded factual agreement screen, no calibration."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import index, read, references
from quantized import judge


def sample(rows, n):
    refs = references(rows)
    bycase = defaultdict(set)
    for k in index(rows):
        if k[4] == "factualaccuracy":
            bycase[k[0], k[1]].add(k[:4])
    rng = np.random.default_rng(2027)
    ids = sorted({k[0] for k in bycase})
    for e in rng.choice(ids, n, replace=False):
        for l in ("en", "zh"):
            keys = sorted(bycase[e, l], key=lambda k: k[3])
            a, b = [keys[i] for i in rng.choice(len(keys), 2, replace=False)]
            common = sorted(set(refs[a]) & set(refs[b]))
            if common:
                yield a, b, common[rng.integers(len(common))]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--cases", type=int, default=12)
    a = p.parse_args()
    run = judge(a.model)
    labels = defaultdict(list)
    for k, r in index(read("private/ratings.jsonl"), True).items():
        if k[4] == "factualaccuracy":
            labels[k[:4]].append(r["value"])
    out = defaultdict(list)
    for i, (x, y, ref) in enumerate(sample(read("private/system.jsonl"), a.cases)):
        probs = run([(ref, x[2]), (ref, y[2])])
        u, v = probs[:, 0] - probs[:, 1]
        diff = np.mean(labels[x]) - np.mean(labels[y])
        out[x[1]].append(np.sign(diff) * np.sign(u - v))
        print(i + 1, flush=True)
    for l, arr in out.items():
        print(
            l,
            "correct / unequal / total",
            arr.count(1),
            len(arr) - arr.count(0),
            len(arr),
        )
