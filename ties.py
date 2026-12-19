"""Case-disjoint tie estimation and order-preserving partition decoding."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from grader import axes, folds, index, read, render, vote, write
from offset import shrink
from panel_run import RECIPE
from scoring import options
from screen import cluster, loadmodels
from stack import estimate, groups, inputs


def decode(s, prob, gap, strength):
    if len(s) > 10:
        raise ValueError("Unsupported group size")
    base = cluster(s[None, :], gap)[0]
    if not strength:
        return base
    order = np.argsort(s)
    i, j = np.triu_indices(len(s), 1)
    gain = (base[i] == base[j]).astype(float) * 2 - 1 + strength * (prob - 0.5)
    cuts = np.arange(2 ** (len(s) - 1))[:, None] >> np.arange(len(s) - 1) & 1
    ids = np.cumsum(np.pad(cuts, ((0, 0), (1, 0))), axis=1)[:, np.argsort(order)]
    allowed = ((ids[:, i] == ids[:, j]) | (s[i] != s[j])).all(axis=1)
    score = (ids[:, i] == ids[:, j]) @ gain
    chosen = ids[np.argmax(np.where(allowed, score, -np.inf))]
    return np.array([s[chosen == z].mean() for z in chosen])


def pairs(x, blocks):
    feat = []
    for b in blocks:
        mat = np.stack([x[k] for k in b])
        i, j = np.triu_indices(len(b), 1)
        diff = abs(mat[i] - mat[j])
        feat.extend(
            np.c_[
                diff[:, 8],
                diff[:, :8].mean(1),
                diff[:, 9:].mean(1),
                abs((mat[i, 8] + mat[j, 8]) * 0.5 - 0.5),
                diff[:, :8].std(1),
            ]
        )
    return np.array(feat)


def raw_panel(l, m, block, models, scores):
    if l == "en" or m == "completeness":
        name, gap = RECIPE[l][m]
        s = dict(
            options({n: np.array([[d[k] for k in block]]) for n, d in models.items()})
        )[name][0]
    else:
        gap = dict(disagree=0.2, factualaccuracy=0.25, overall=0.2, relevance=0.15)[m]
        s = np.array([scores[k] for k in block])
    return s, gap


def predict(train, test, models, gold):
    scores = estimate(train, test, gold)["blend0.3"]
    labels = defaultdict(dict)
    for k, r in gold.items():
        if k[:-1] in train:
            labels[k[:-1]][k[-1]] = r["value"]
    out = defaultdict(dict)
    for l in ("en", "zh"):
        for m in axes(l):
            tr, te = groups(train, l, m), groups(test, l, m)
            y = [
                vote(labels[a], labels[b]) == 0
                for block in tr
                for a, b in combinations(block, 2)
            ]
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.025))
            if len(set(y)) > 1:
                prob = classifier.fit(pairs(train, tr), y).predict_proba(
                    pairs(test, te)
                )[:, 1]
            else:
                prob = np.full(sum(len(b) * (len(b) - 1) // 2 for b in te), float(y[0]))
            pos = 0
            for block in te:
                count = len(block) * (len(block) - 1) // 2
                p = prob[pos : pos + count]
                pos += count
                s, gap = raw_panel(l, m, block, models, scores)
                for strength in (0, 4, 8, 100):
                    pred = decode(s, p, gap, strength)
                    out[str(strength)].update(zip(block, np.clip(pred, 0, 1)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--inner", required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    models = loadmodels("runs/panel" + str(a.seed))
    full = inputs(models)
    gold = index(read("private/ratings.jsonl"), True)
    rows = read("private/system.jsonl")
    outputs = defaultdict(dict)
    for i, (tr, te) in enumerate(folds(full, 5, a.seed)):
        train = inputs(loadmodels(Path(a.inner) / str(i)))
        if {k[0] for k in train} != tr:
            raise ValueError("Invalid inner cache")
        held = {k: v for k, v in full.items() if k[0] in te}
        for n, p in predict(train, held, models, gold).items():
            outputs[n].update(p)
    for n, p in outputs.items():
        dest = a.out / n
        dest.mkdir(parents=True, exist_ok=False)
        write(
            dest / "prediction.jsonl", shrink(render(rows, p), {"en": 0.5, "zh": 0.75})
        )


if __name__ == "__main__":
    main()
