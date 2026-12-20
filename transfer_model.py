"""Independent, graph-free matched retrieval controls and bilingual kernel grader."""

from collections import defaultdict

import numpy as np
from scipy.linalg import solve

from evidence import uid
from grader import index, read
from screen import cluster
from transfer_folds import splits
from transfer_score import relative

# Identical learner, splits and decoder for every feature block.
ARMS = {
    "sparse": ("style", "lex"),
    "dense": ("style", "sent", "vec", "delta"),
    "late": ("style", "token"),
    "multi": ("style", "lex", "sent", "vec", "delta", "token", "nli"),
    "joint": ("style", "lex", "sent", "vec", "delta", "token", "nli", "cons"),
    "source": ("author",),
    "joint_source": (
        "style",
        "lex",
        "sent",
        "vec",
        "delta",
        "token",
        "nli",
        "cons",
        "author",
    ),
}
GAP = {
    "en": {
        "disagree": 0.35,
        "completeness": 0.1,
        "factualaccuracy": 0.1,
        "overall": 0.1,
    },
    "zh": {
        "disagree": 0.20,
        "completeness": 0.15,
        "factualaccuracy": 0.25,
        "overall": 0.20,
        "relevance": 0.15,
    },
}


def features(rows, path):
    z = {h: {n: np.asarray(v) for n, v in f.items()} for h, f in read(path)}
    return {k[:4]: z[uid(k[:4])] for k in dict.fromkeys(key[:4] for key in index(rows))}


def block_kernel(a, fit, dense=False):
    x = a - a[fit].mean(0)
    if dense:
        x = x / np.maximum(1.0e-6, np.linalg.norm(x, axis=1, keepdims=True))
    else:
        x = np.clip(x / np.maximum(1.0e-6, a[fit].std(0)), -3, 3) / np.sqrt(x.shape[1])
    h = x @ x.T
    return 0.5 * h + 0.5 * np.exp(
        h - 0.5 * (h.diagonal()[:, None] + h.diagonal()[None, :])
    )


def gram(keys, features, tr):
    match = {(k[0], k[1], k[3]): k for k in features}
    mask = np.array([k[0] in tr for k in keys])
    other = [match.get((k[0], "en" if k[1] == "zh" else "zh", k[3]), k) for k in keys]
    kernels = {}
    for name in features[keys[0]]:

        def apply(kk, name=name):
            return block_kernel(
                np.stack([features[k][name] for k in kk]),
                mask,
                name in ("vec", "delta"),
            )

        kernels[name] = 0.65 * apply(keys) + 0.35 * apply(other)
    a = np.asarray([k[3] for k in keys])
    # The source ablation is categorical only. Unseen sources cannot match training.
    kernels["author"] = (a[:, None] == a[None, :]).astype(float)
    return kernels


def regress(K, Y, tr, te, alpha):
    co = solve(
        K[np.ix_(tr, tr)] + alpha * np.eye(len(tr)),
        Y[tr],
        assume_a="pos",
        check_finite=True,
    )
    return K[np.ix_(te, tr)] @ co


def center_kernel(h, n):
    a = h.reshape(-1, n, len(h))
    q = (a - a.mean(1, keepdims=True)).reshape(h.shape)
    b = q.reshape(len(h), -1, n)
    return (b - b.mean(2, keepdims=True)).reshape(h.shape)


def fit_one(panels, feat, tr, te, arms=ARMS, times=None):
    if tr & te:
        raise ValueError("case overlap")
    pred = defaultdict(dict)
    for lang, axes in GAP.items():
        keys = [k for k in feat if k[1] == lang]
        pos = {k: i for i, k in enumerate(keys)}
        blocks = gram(keys, feat, tr)
        bank = {
            name: np.mean([blocks[t] for t in ts], axis=0) for name, ts in arms.items()
        }
        for axis in axes:
            groups, y, *_ = panels[lang, axis]
            fit = np.array([b[0][0] in tr for b in groups])
            if not all(b[0][0] in tr | te for b in groups):
                raise ValueError("unexpected case")
            n = y.shape[1]
            ix = np.array([pos[k[:4]] for b in groups for k in b])
            a = np.flatnonzero(fit.repeat(n))
            b = np.flatnonzero(~fit.repeat(n))
            train = y[fit]
            abs_y = train.mean(2).ravel()
            rel_y = relative(train).mean(2).ravel()
            Y = np.zeros((len(ix), 2))
            Y[a, 0] = abs_y - abs_y.mean()
            Y[a, 1] = rel_y
            held = [k for g, inc in zip(groups, fit) if not inc for k in g]
            for name, K in bank.items():
                from time import perf_counter

                start = perf_counter()
                h = K[np.ix_(ix, ix)]
                d = (regress(h, Y[:, 0], a, b, 1.6) + abs_y.mean()).reshape(-1, n)
                r = regress(center_kernel(h, n), Y[:, 1], a, b, 1.6).reshape(-1, n)
                p = (
                    d.mean(1, keepdims=True)
                    + 0.6 * (d - d.mean(1, keepdims=True))
                    + 0.4 * 0.21 * r
                )
                pred[name].update(zip(held, p.ravel()))
                if times is not None:
                    times[name] = times.get(name, 0) + perf_counter() - start
    return pred


def predict(rows, panels, feat, seed, strict, arms=ARMS, times=None):
    pred = defaultdict(dict)
    for tr, te in splits(rows, seed, strict):
        for name, m in fit_one(panels, feat, tr, te, arms, times).items():
            if pred[name].keys() & m.keys():
                raise ValueError("overlap")
            pred[name].update(m)
    return pred


def quant(v):
    return np.rint(np.clip(v, 0, 1) * 2**30) / 2**30


def decode(panels, raw, scale=1):
    out = {}
    for (l, m), (groups, *_) in panels.items():
        s = np.asarray([[raw[k] for k in g] for g in groups])
        s = cluster(s, GAP[l][m] * scale)
        avg = s.mean(1, keepdims=True)
        z = quant(0.5 + 0.49 * (s - avg + (0.5 if l == "en" else 0.75) * (avg - 0.5)))
        out.update(zip([k for g in groups for k in g], z.ravel()))
    return out
