"""Sentence retrieval, independent reference support and a multi-kernel judge."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

from experiment import grouped
from features import segments, vectors
from grader import axes, build, index, norm, read, references, render, write


def describe(k, refs, emb):
    def mat(s):
        return np.stack([emb[x] for x in segments(s)])

    a = mat(norm(k[2]))
    panels = [mat(s) for s in refs]
    b = np.vstack(panels)
    sim = a @ b.T
    # Weighted graph between sentences from different experts, excluding self.
    owners = np.repeat(np.arange(len(panels)), [len(x) for x in panels])
    edges = np.maximum(b @ b.T - 0.80, 0) ** 2
    edges[owners[:, None] == owners[None, :]] = 0
    prior = 1.0 / np.bincount(owners)[owners] / len(panels)
    trans = edges / np.maximum(edges.sum(1, keepdims=True), 1e-10)
    trans[edges.sum(1) == 0] = prior
    mass = prior.copy()
    for _ in range(15):
        mass = 0.3 * prior + 0.7 * mass @ trans
    hits = sim.max(0)
    nearest = np.stack([(a @ p.T).max(1) for p in panels])
    flat = np.array(
        [
            hits.mean(),
            hits.max(),
            sim.max(1).mean(),
            sim.max(1).min(),
            nearest.mean(),
            nearest.std(),
            hits.std(),
            np.median(hits),
        ]
    )
    graph = np.array(
        [
            mass @ hits,
            mass @ ((hits - mass @ hits) ** 2),
            mass @ hits - prior @ hits,
            (sim @ mass).mean(),
            np.dot(mass, hits > 0.9),
            np.dot(mass, hits > 0.85),
        ]
    )
    return a.mean(0), b.mean(0), flat, graph


def kernels(keys, train, x, desc):
    tr = np.array([k[0] in train for k in keys])
    c = [k[2] for k in keys]
    tf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=3,
        sublinear_tf=True,
        max_features=35000,
    )
    tf.fit([s for i, s in enumerate(c) if tr[i]])
    mat = tf.transform(c)
    word = (mat @ mat.T).toarray()

    def gram(f):
        z = StandardScaler().fit(f[tr]).transform(f).clip(-4, 4)
        return z @ z.T / z.shape[1]

    lex = gram(np.stack([x[k] for k in keys]))
    a, b, flat, g = [np.stack([d[j] for d in desc]) for j in range(4)]

    def center(f):
        u = normalize(f - f[tr].mean(0))
        return u @ u.T

    base = word + 0.45 * lex
    semantic = base + center(a) + 0.4 * center(a - b) + 0.45 * center(b)
    ret = semantic + 0.55 * gram(flat)
    return {
        "lex": base,
        "dense": semantic,
        "retrieve": ret,
        "graph": ret + 0.35 * gram(g),
    }


def run(seed, encoder, test=None):
    rows = read("private/system.jsonl")
    ratings = index(read("private/ratings.jsonl"), True)
    if ratings.keys() != index(rows).keys():
        raise ValueError("keys differ")
    y = defaultdict(list)
    for k, v in ratings.items():
        y[k[:-1]].append(v["value"])
    labels = {k: np.mean(v) for k, v in y.items()}
    ids = {k[0]: k[0] for k in y}
    folds = list(grouped(ids, 5, seed))
    target = rows
    if test:
        target = read(test)
        held = {k[0] for k in index(target)}
        if held & set(ids):
            raise ValueError("case overlap")
        folds = [(set(ids), held)]
        rows = rows + target
    x = build(rows)
    refs = references(rows)
    emb = vectors(
        {s for k, rs in refs.items() for t in [norm(k[2]), *rs] for s in segments(t)},
        encoder,
        "private/vectors.sqlite",
    )
    results = defaultdict(dict)
    for l in ["en", "zh"]:
        keys = list(dict.fromkeys(k[:4] for k in x if k[1] == l))
        features = {k[:4]: v for k, v in x.items()}
        desc = [describe(k, refs[k], emb) for k in keys]
        for train, held in folds:
            K = kernels(keys, train, features, desc)
            for m in axes(l):
                a = [i for i, k in enumerate(keys) if k[0] in train and (*k, m) in x]
                b = [i for i, k in enumerate(keys) if k[0] in held and (*k, m) in x]
                t = np.array([labels[(*keys[i], m)] for i in a])
                for name, h in K.items():
                    for reg in [1, 5]:
                        alpha = solve(
                            h[np.ix_(a, a)] + reg * np.eye(len(a)),
                            t - t.mean(),
                            assume_a="pos",
                        )
                        pred = np.clip(t.mean() + h[np.ix_(b, a)] @ alpha, 0, 1)
                        results[name + str(reg)].update(
                            {(*keys[i], m): float(v) for i, v in zip(b, pred)}
                        )
    return target, results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--test")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows, models = run(a.seed, a.encoder, a.test)
    out = Path(a.out)
    out.mkdir(exist_ok=False, parents=True)
    for name, v in models.items():
        write(out / (name + ".jsonl"), render(rows, v))
