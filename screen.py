"""Fast exploratory estimates. Confirm selected recipes using organizer code."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from grader import axes, index, read, vote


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
    for name in ["lex", "dense", "retrieve", "graph"]:
        mat[name] = (mat[name + "1"] + mat[name + "5"]) / 2
    mat["mix"] = (mat["lex"] + mat["graph"]) / 2
    for n, s in mat.items():
        if n.endswith(("1", "5")):
            continue
        for gap in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
            yield n, gap, evaluate(cluster(s, gap))


def cluster(s, gap):
    y = s.copy()
    for i, row in enumerate(s):
        groups = [[j] for j in np.argsort(row)]
        while len(groups) > 1:
            w, k = min(
                (row[b[-1]] - row[a[0]], k)
                for k, (a, b) in enumerate(zip(groups, groups[1:]))
            )
            if w > gap:
                break
            groups[k] += groups.pop(k + 1)
        for g in groups:
            y[i, g] = row[g].mean()
    return y


def loadmodels(folder):
    return {
        f.stem: {k[:-1]: r["value"] for k, r in index(read(f)).items()}
        for f in Path(folder).glob("*.jsonl")
    }


if __name__ == "__main__":
    gold = index(read("private/ratings.jsonl"))
    models = loadmodels("runs/retrieval")
    for lang in ["en", "zh"]:
        total = defaultdict(float)
        for m in axes(lang):
            opts = list(scores(gold, lang, m, models))
            for n, g, v in opts:
                if g == (0.20 if m in ("disagree", "relevance") else 0.1):
                    total[n] += v
            print(
                lang,
                m,
                [
                    (n, round(g, 2), round(s, 4))
                    for n, g, s in sorted(opts, key=lambda t: -t[-1])[:4]
                ],
                flush=True,
            )
        print(lang, dict(total))
