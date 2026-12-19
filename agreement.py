"""Bounds for the public rater-unknown score on this specific panel only."""

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from grader import index, read


def bounds(y):
    # Equal-size panels. Orthogonal projection onto one output per candidate.
    def cap(x):
        return x.mean(axis=1).std() / x.std()

    # Kendall tau-b is cosine similarity of pairwise signs. A prediction
    # repeats a sign across every cross-panel comparison, zero within item.
    num = den = 0
    for i in range(len(y)):
        v = np.sign(y[i, :, None] - y[i + 1 :, None, :])
        num += np.sum(v.mean(axis=(1, 2)) ** 2) * y.shape[1] ** 2
        den += np.sum(v**2)
        den += np.sum(y[i, :, None] != y[i, None, :]) / 2
    return np.array([cap(y), cap(rankdata(y).reshape(y.shape)), np.sqrt(num / den)])


if __name__ == "__main__":
    data = defaultdict(lambda: defaultdict(list))
    for k, r in index(read("private/ratings.jsonl"), True).items():
        data[k[1], k[4]][k[:-1]].append(r["value"])
    for l in ("en", "zh"):
        scores = []
        for (lang, m), values in data.items():
            if l != lang:
                continue
            y = np.array(list(values.values()))
            v = bounds(y)
            print(
                l, m, v.round(4), "unanimous", round((np.ptp(y, axis=1) == 0).mean(), 3)
            )
            scores.append(v.mean())
        print(l, np.mean(scores), (2 + np.mean(scores)) / 3)
