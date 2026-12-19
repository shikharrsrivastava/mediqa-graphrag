"""Measure the selected stack's pair direction on the exact Qwen pilot subset."""

from collections import defaultdict

import numpy as np

from grader import index, read
from pilot import sample

if __name__ == "__main__":
    scores = {}
    for key, path in [
        ("gold", "private/ratings.jsonl"),
        ("panel", "runs/opt2027/selected/prediction.jsonl"),
    ]:
        a = defaultdict(list)
        for k, r in index(read(path)).items():
            if k[4] == "factualaccuracy":
                a[k[:4]].append(r["value"])
        scores[key] = {k: np.mean(v) for k, v in a.items()}
    results = defaultdict(list)
    for x, y, ref in sample(read("private/system.jsonl"), 12):
        g, p = [np.sign(a[x] - a[y]) for a in scores.values()]
        if g:
            results[x[1]].append(g * p)
    for l, arr in results.items():
        print(l, "correct, tie, incorrect", arr.count(1), arr.count(0), arr.count(-1))
