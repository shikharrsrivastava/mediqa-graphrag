"""Pairwise preferences with held-out graph retrieval features."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from claims import load
from experiment import evaluate
from grader import SCORER, axes, digest, folds, index, read, render, write
from offset import shrink
from screen import cluster, loadmodels
from stack import estimate, groups, inputs
from ties import raw_panel


def preference(a, b):
    shared = a.keys() & b.keys()
    if not shared:
        raise ValueError("No shared source")
    return np.mean([np.sign(a[t] - b[t]) for t in shared])


def rank_fold(train, held, models, gold, features):
    if {k[0] for k in train} & {k[0] for k in held}:
        raise ValueError("Case overlap")
    truth = {k: r for k, r in gold.items() if k[:-1] in train}
    scores = estimate(train, held, truth)["blend0.3"]
    labels = defaultdict(dict)
    for k, r in truth.items():
        labels[k[:-1]][k[-1]] = r["value"]
    result = defaultdict(dict)
    for l in ["en", "zh"]:
        for m in axes(l):
            pairs = [(a, b) for g in groups(train, l, m) for a, b in combinations(g, 2)]
            y = [preference(labels[a], labels[b]) for a, b in pairs]
            for arm in ["panel", "graph"]:

                def vec(k):
                    v = train[k] if k in train else held[k]
                    return v if arm == "panel" else np.r_[v, features[k[:4]]]

                model = Ridge(alpha=3, fit_intercept=False).fit(
                    np.stack([vec(a) - vec(b) for a, b in pairs]), y
                )
                for block in groups(held, l, m):
                    raw, gap = raw_panel(l, m, block, models, scores)
                    utility = model.predict(np.stack([vec(k) for k in block]))
                    delta = 0.5 * (utility - utility.mean())
                    blended = raw.mean() + 0.75 * (raw - raw.mean()) + 0.25 * delta
                    result[arm].update(
                        zip(block, np.clip(cluster(blended[None, :], gap)[0], 0, 1))
                    )
    return result


def main(seed, inner):
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Unexpected scorer")
    rows = read("private/system.jsonl")
    gold = index(read("private/ratings.jsonl"), True)
    if index(rows).keys() != gold.keys():
        raise ValueError("Template mismatch")
    ev = load(rows, "private/graph/consensus.jsonl")
    models = loadmodels("runs/panel" + str(seed))
    full = inputs(models)
    vals = defaultdict(dict)
    for i, (tr, te) in enumerate(folds(full, 5, seed)):
        train = inputs(loadmodels(inner / str(i)))
        if {k[0] for k in train} != tr:
            raise ValueError("Cache mismatch")
        held = {k: v for k, v in full.items() if k[0] in te}
        for arm, p in rank_fold(train, held, models, gold, ev).items():
            if vals[arm].keys() & p.keys():
                raise ValueError("Repeated row")
            vals[arm].update(p)
    for arm, p in vals.items():
        if p.keys() != full.keys():
            raise ValueError("Incomplete predictions")
        folder = Path(f"runs/rank{seed}") / arm
        folder.mkdir(exist_ok=False, parents=True)
        write(
            folder / "prediction.jsonl", shrink(render(rows, p), dict(en=0.5, zh=0.75))
        )
        evaluate("official_scorer.py", "private/ratings.jsonl", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[2027, 73], default=2027)
    parser.add_argument("--inner", type=Path, required=True)
    a = parser.parse_args()
    main(a.seed, a.inner)
