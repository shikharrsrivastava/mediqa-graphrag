"""Reduce noisy between-case shifts without changing any within-case order or tie."""

from collections import defaultdict

import numpy as np

from grader import index, render


def shrink(rows, weight):
    groups = defaultdict(dict)
    for k, r in index(rows).items():
        groups[k[0], k[1], k[4]][k[:-1]] = r["value"]
    pred = {}
    for (_, lang, _), group in groups.items():
        s = np.array(list(group.values()))
        v = 0.5 + 0.49 * (s - s.mean() + weight[lang] * (s.mean() - 0.5))
        # Binary fixed point keeps all-tied group standard deviations exactly zero.
        pred.update(zip(group, np.rint(v * 2**30) / 2**30))
    return render(rows, pred)
