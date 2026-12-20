"""Fit separate absolute and within-panel predictors, without author ID features."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler, normalize

from experiment import grouped
from features import segments, vectors
from grader import axes, build, index, norm, read, references, render, write
from retrieval import describe, kernels


def fit_panel(rows, truth, seed, encoder, test=None, nfolds=5, *, families=None):
    gold = index(truth, True)
    if index(rows).keys() != gold.keys():
        raise ValueError("mismatched rows")
    ids = {k[0]: (families[k[0]] if families is not None else k[0]) for k in gold}
    folds = list(grouped(ids, nfolds, seed))
    if test:
        target = {k[0] for k in index(test)}
        if target & set(ids):
            raise ValueError("overlap")
        rows = rows + test
        folds = [(set(ids), target)]
    ratings = defaultdict(dict)
    for k, r in gold.items():
        ratings[k[:-1]][k[-1]] = r["value"]
    feats = build(rows)
    refs = references(rows)
    emb = vectors(
        {s for k, rs in refs.items() for t in [norm(k[2]), *rs] for s in segments(t)},
        encoder,
        "private/vectors.sqlite",
    )
    x = {k[:4]: v for k, v in feats.items()}
    desc = {k: describe(k, refs[k], emb) for k in x}
    match = {(k[0], k[1], k[3]): k for k in x}
    result = defaultdict(dict)
    for lang in ["en", "zh"]:
        keys = [k for k in x if k[1] == lang]

        def other(k):
            return match.get((k[0], "zh" if lang == "en" else "en", k[3]), k)

        def row(k):
            c, r, f, g = desc[k]
            return np.r_[
                x[k],
                f,
                g,
                np.linalg.norm(c - r),
                np.dot(c, r),
                np.linalg.norm(c),
                len(segments(k[2])),
                np.log1p(len(k[2])),
            ]

        raw = np.stack([row(k) for k in keys])
        cross = np.stack([row(other(k)) for k in keys])
        delta = np.stack([desc[k][0] - desc[k][1] for k in keys])
        second = np.stack([desc[other(k)][0] for k in keys])
        for train, held in folds:
            mask = np.array([k[0] in train for k in keys])
            K = kernels(keys, train, x, [desc[k] for k in keys])

            def lin(a):
                z = normalize(a - a[mask].mean(0))
                return z @ z.T

            def rbf(a):
                z = StandardScaler().fit(a[mask]).transform(a).clip(-3, 3)
                h = z @ z.T / z.shape[1]
                return np.exp(h - 0.5 * (h.diagonal()[:, None] + h.diagonal()[None, :]))

            base = (K["lex"] + K["retrieve"]) / 2
            rich = base + rbf(raw) + 0.4 * lin(delta)
            both = rich + 0.5 * lin(second) + 0.6 * rbf(cross)
            for m in axes(lang):
                ix = [i for i, k in enumerate(keys) if (*k, m) in feats]
                sub = [(*keys[i], m) for i in ix]
                tr = np.flatnonzero(mask[ix])
                te = np.flatnonzero(~mask[ix])
                blocks = defaultdict(list)
                for i, k in enumerate(sub):
                    blocks[k[0]].append(i)
                M = np.zeros((len(ix), len(ix)))
                Y = np.zeros((len(ix), 2))
                for e, ii in blocks.items():
                    M[np.ix_(ii, ii)] = 1 / len(ii)
                    if e in train:
                        r = np.array(
                            [
                                [ratings[sub[i]][t] for t in sorted(ratings[sub[i]])]
                                for i in ii
                            ]
                        )
                        Y[ii, 0] = r.mean(1)
                        Y[ii, 1] = ((r - r.mean(0)) / np.maximum(1e-6, r.std(0))).mean(
                            1
                        )
                C = np.eye(len(ix)) - M
                mu = Y[tr, 0].mean()

                def add(name, p):
                    result[name].update({sub[j]: float(v) for j, v in zip(te, p)})

                for name, kernel in [("base", base), ("rich", rich), ("both", both)]:
                    H = kernel[np.ix_(ix, ix)]

                    def pred(h, r, t):
                        return h[np.ix_(te, tr)] @ solve(
                            h[np.ix_(tr, tr)] + r * np.eye(len(tr)),
                            t[tr],
                            assume_a="pos",
                        )

                    direct = mu + pred(H, 3, Y[:, 0] - mu)
                    rel = pred(C @ H @ C, 3, Y[:, 1])
                    add(name, direct)
                    add(name + "rel", rel)
                a = raw[ix]
                f = np.c_[a, C @ a, cross[ix], C @ cross[ix]]
                model = ExtraTreesRegressor(
                    n_estimators=96,
                    min_samples_leaf=4,
                    max_features=0.45,
                    random_state=seed,
                    n_jobs=1,
                )
                p = model.fit(f[tr], Y[tr]).predict(f[te])
                add("trees", p[:, 0])
                add("treesrel", p[:, 1])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--test")
    a = p.parse_args()
    rows = read("private/system.jsonl")
    test = read(a.test) if a.test else None
    data = fit_panel(rows, read("private/ratings.jsonl"), a.seed, a.encoder, test)
    a.out.mkdir(parents=True, exist_ok=False)
    for name, d in data.items():
        if name.endswith("rel"):
            d = {k: 0.5 + 0.2 * v for k, v in d.items()}
        write(
            a.out / (name + ".jsonl"),
            render(test or rows, {k: np.clip(v, 0, 1) for k, v in d.items()}),
        )
