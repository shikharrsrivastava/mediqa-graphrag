"""Learn residual effects of reference support under held-out encounter evaluation."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from evidence import uid
from grader import axes, folds, index, read, references, render, write
from offset import shrink
from screen import cluster, loadmodels
from stack import estimate, groups, inputs
from ties import raw_panel


def aggregate(rows, path):
    cache = defaultdict(list)
    for h, a, b in read(path):
        cache[h].append([a, b])
    result = {}
    for k, r in references(rows).items():
        values = np.array(cache[uid(k)])
        if values.shape != (len(r), 2) or not r or not np.isfinite(values).all():
            raise ValueError("Missing or invalid evidence")
        result[k] = np.r_[values.mean(0), values.max(0), values.std(0)]
    return result


def preserve(old, delta):
    """Apply support corrections to whole tie classes, retaining their order."""
    levels, idx = np.unique(old, return_inverse=True)
    scale = min(0.08, np.min(np.diff(levels)) * 0.4) if len(levels) > 1 else 0.08
    shifts = np.array([delta[idx == i].mean() for i in range(len(levels))])
    # Keep a margin at the boundaries so distinct levels remain distinct.
    moved = levels + np.clip(shifts, -scale, scale)
    return (moved[idx] + 0.08) / 1.16


def correct(train, held, models, gold, ev):
    scores = estimate(train, held, gold)["blend0.3"]
    labels = defaultdict(list)
    for k, r in gold.items():
        if k[:-1] in train:
            labels[k[:-1]].append(r["value"])
    outs = defaultdict(dict)
    for l in ("en", "zh"):
        for m in axes(l):
            tr = [k for b in groups(train, l, m) for k in b]
            te = groups(held, l, m)
            x = np.array([train[k][8] for k in tr])
            e = np.stack([ev[k[:4]] for k in tr])
            y = np.array([np.mean(labels[k]) for k in tr])
            # Partial out the existing ensemble to avoid counting the same evidence twice.
            base = Ridge(alpha=0.05).fit(x[:, None], e)
            extra = Ridge(alpha=3).fit(e - base.predict(x[:, None]), y - x)
            for block in te:
                s, gap = raw_panel(l, m, block, models, scores)
                z = np.stack([ev[k[:4]] for k in block])
                residual = z - base.predict(np.array([[held[k][8]] for k in block]))
                delta = residual @ extra.coef_
                old = cluster(s[None, :], gap)[0]
                adjusted = preserve(np.clip(old, 0, 1), delta)
                outs["fixed"].update(zip(block, adjusted))
                for name, w in [("control", 0), ("half", 0.5), ("full", 1.0)]:
                    v = cluster((s + w * delta)[None, :], gap)[0]
                    outs[name].update(zip(block, np.clip(v, 0, 1)))
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--inner", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", default="private/nli.jsonl")
    p.add_argument("--test")
    p.add_argument("--test-panel")
    p.add_argument("--test-cache")
    a = p.parse_args()
    rows = read("private/system.jsonl")
    ev = aggregate(rows, a.cache)
    gold = index(read("private/ratings.jsonl"), True)
    full = inputs(loadmodels("runs/panel" + str(a.seed)))
    if a.test:
        rows = read(a.test)
        models = loadmodels(a.test_panel)
        ev.update(aggregate(rows, a.test_cache))
        outs = correct(full, inputs(models), models, gold, ev)
    else:
        if not a.inner:
            p.error("Provide --inner")
        models = loadmodels("runs/panel" + str(a.seed))
        outs = defaultdict(dict)
        for i, (tr, te) in enumerate(folds(full, 5, a.seed)):
            train = inputs(loadmodels(a.inner / str(i)))
            if {k[0] for k in train} != tr:
                raise ValueError("Invalid inner cache")
            held = {k: v for k, v in full.items() if k[0] in te}
            for name, vals in correct(train, held, models, gold, ev).items():
                outs[name].update(vals)
    for name, vals in outs.items():
        dest = a.out / name
        dest.mkdir(exist_ok=False, parents=True)
        write(
            dest / "prediction.jsonl", shrink(render(rows, vals), dict(en=0.5, zh=0.75))
        )


if __name__ == "__main__":
    main()
