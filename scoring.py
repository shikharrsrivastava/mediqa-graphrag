"""Exploratory panel model screen. Confirm using the official scorer."""

from collections import defaultdict

import numpy as np

from grader import axes, index, read
from screen import cluster, loadmodels


def options(mat):
    for n in ["base", "rich", "both", "trees", "ensemble"]:
        if n == "ensemble":
            a = np.mean([mat[i] for i in ["base", "rich", "both", "trees"]], 0)
            b = np.mean([mat[i + "rel"] for i in ["base", "rich", "both", "trees"]], 0)
        else:
            a, b = mat[n], mat[n + "rel"]
        yield n, a
        yield (
            n + "mix",
            0.5 * a + 0.5 * (a.mean(1, keepdims=True) + b - b.mean(1, keepdims=True)),
        )
        yield n + "rank", a.mean(1, keepdims=True) + b - b.mean(1, keepdims=True)


from itertools import combinations

from scipy.stats import kendalltau, rankdata

from grader import vote


def scores(gold, lang, m, models):
    blocks = defaultdict(dict)
    for k, r in gold.items():
        if k[1] == lang and k[4] == m:
            blocks[k[0]].setdefault(k[:-1], {})[k[-1]] = r["value"]
    pairs = list(combinations(range(len(next(iter(blocks.values())))), 2))
    a, b = np.array(pairs).T
    counts = len(pairs)
    ratings = np.array(
        [[[v[t] for t in sorted(v)] for v in d.values()] for d in blocks.values()]
    )

    def z(x):
        return (x - x.mean(1, keepdims=True)) / np.maximum(
            1e-12, x.std(1, keepdims=True)
        )

    adv = z(ratings).mean(-1).ravel()
    prefs = np.array(
        [
            [vote(list(d.values())[i], list(d.values())[j]) for i, j in pairs]
            for d in blocks.values()
        ]
    )

    def corr(x, y):
        return (
            np.corrcoef(x, y)[0, 1]
            + np.corrcoef(rankdata(x), rankdata(y))[0, 1]
            + kendalltau(x, y).statistic
        ) / 3

    def evaluate(s):
        r = z(s).ravel()
        if r.std() < 1e-8:
            return -10
        d = corr(ratings.ravel(), np.repeat(s.ravel(), ratings.shape[2]))
        rel = corr(adv, r)
        acc = (np.sign(s[:, a] - s[:, b]) == prefs).mean()
        weight = counts / (19 if lang == "en" else 50)
        return ((d + rel) / len(axes(lang)) + weight * acc) / 3

    mat = {
        n: np.array([[v[k] for k in d] for d in blocks.values()])
        for n, v in models.items()
    }

    for n, s in options(mat):
        for gap in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
            val = evaluate(cluster(s, gap))
            if np.isfinite(val):
                yield (round(float(val), 6), n, gap)


if __name__ == "__main__":
    gold = index(read("private/ratings.jsonl"))
    models = loadmodels("runs/panel2027")
    for lang in ["en", "zh"]:
        for m in axes(lang):
            opts = sorted(scores(gold, lang, m, models), reverse=True)
            print(lang, m, opts[:4], flush=True)
