"""Grouped out-of-fold test of retrieval and score integration."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from claim_eval import one_fold
from claims import load
from experiment import evaluate
from grader import SCORER, axes, digest, folds, index, read, render, write
from offset import shrink
from screen import cluster, loadmodels
from stack import estimate, groups, inputs
from ties import raw_panel


def pool(train, held, models, gold, ev):
    if {k[0] for k in train} & {k[0] for k in held}:
        raise ValueError("Case overlap")
    labels = defaultdict(list)
    for k, r in gold.items():
        if k[:-1] in train:
            labels[k[:-1]].append(r["value"])
    scores = estimate(train, held, gold)["blend0.3"]
    out = {}

    def build(d, blocks):
        mat = []
        for b in blocks:
            # Include sibling metrics, plus deviations from the local candidate mean.
            a = np.stack([np.r_[d[k], ev[k[:4]]] for k in b])
            mat.append(np.c_[a, a - a.mean(0)])
        return np.vstack(mat)

    for lang in ("en", "zh"):
        for metric in axes(lang):
            tr = groups(train, lang, metric)
            te = groups(held, lang, metric)
            scaler = StandardScaler()
            x = scaler.fit_transform(build(train, tr)).clip(-3, 3)
            z = scaler.transform(build(held, te)).clip(-3, 3)
            y = np.array([np.mean(labels[k]) - train[k][8] for b in tr for k in b])
            delta = Ridge(alpha=len(y) * 0.4).fit(x, y).predict(z)
            j = 0
            for b in te:
                s, gap = raw_panel(lang, metric, b, models, scores)
                result = cluster((s + 0.65 * delta[j : j + len(b)])[None, :], gap)[0]
                out.update(zip(b, np.clip(result, 0, 1)))
                j += len(b)
    return out


def main(seed, inner, cache, folder):
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Scorer mismatch")
    rows = read("private/system.jsonl")
    gold = index(read("private/ratings.jsonl"), True)
    if index(rows).keys() != gold.keys():
        raise ValueError("Template mismatch")
    feats = {
        arm: load(rows, cache / (arm + ".jsonl")) for arm in ("focus", "stratdense")
    }
    models = loadmodels("runs/panel" + str(seed))
    full = inputs(models)
    values = defaultdict(dict)
    for i, (tr, te) in enumerate(folds(full, 5, seed)):
        train = inputs(loadmodels(inner / str(i)))
        if {k[0] for k in train} != tr:
            raise ValueError("Cache mismatch")
        held = {k: v for k, v in full.items() if k[0] in te}
        for arm, ev in feats.items():
            for prefix, method in [("", one_fold), ("pool-", pool)]:
                out = values[prefix + arm]
                if out.keys() & held.keys():
                    raise ValueError("Overlap")
                out.update(method(train, held, models, gold, ev))
    for arm, pred in values.items():
        if pred.keys() != full.keys():
            raise ValueError("Missing prediction")
        path = folder / arm
        path.mkdir(exist_ok=False, parents=True)
        write(
            path / "prediction.jsonl", shrink(render(rows, pred), dict(en=0.5, zh=0.75))
        )
        evaluate("official_scorer.py", "private/ratings.jsonl", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[2027, 73], required=True)
    p.add_argument("--inner", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("private"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.seed, a.inner, a.cache, a.out)
