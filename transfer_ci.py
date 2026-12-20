"""Paired encounter bootstrap. Compute Kendall contributions once per pair of cases."""

import numpy as np

from transfer_score import relative


def correlations(x, y, w):
    n = len(x)
    x = x.reshape(n, -1)
    y = y.reshape(n, -1)
    assert x.shape == y.shape
    # Each occurrence of a resampled encounter repeats all its candidate rows.
    weights = np.repeat(w, x.shape[1], axis=1)
    total = weights.sum(1)

    def pearson(a, b):
        def scale(v):
            z = v - (weights * v).sum(1)[:, None] / total[:, None]
            return z / np.sqrt((weights * z * z).sum(1)[:, None])

        return (scale(a) * scale(b) * weights).sum(1)

    def ranks(a):
        _, inv = np.unique(a.ravel(), return_inverse=True)
        levels = inv.max() + 1
        count = np.array(
            [np.bincount(row, minlength=levels) for row in inv.reshape(n, -1)]
        )
        mass = w @ count
        return (np.cumsum(mass, axis=1) - mass * 0.5)[:, inv]

    p = pearson(x.ravel(), y.ravel())
    s = pearson(ranks(x), ranks(y))

    def signs(a):
        return np.sign(a[:, None, :, None] - a[None, :, None, :]).astype(np.int8)

    def gram(q):
        return ((w @ q.sum((2, 3))) * w).sum(1)

    a, b = signs(x), signs(y)
    k = gram(a * b) / np.sqrt(gram(a * a) * gram(b * b))
    return (p + s + k) / 3


def draws(p, vals, w, lang):
    d = []
    r = []
    num = 0
    den = 0
    for (l, m), (blocks, y, adv, (i, j), prefs) in p.items():
        if l != lang:
            continue
        s = np.array([[vals[k] for k in g] for g in blocks])
        d.append(correlations(y, np.repeat(s, y.shape[2], axis=1), w))
        r.append(correlations(adv, relative(s), w))
        num += w @ (np.sign(s[:, i] - s[:, j]) == prefs).sum(1)
        den += w.sum(1) * len(i)
    return (np.mean(d, axis=0) + num / den + np.mean(r, axis=0)) / 3


def intervals(p, values, baseline, methods, reps=500):
    n = len(next(iter(p.values()))[0])
    rng = np.random.default_rng(2027)
    w = np.vstack(
        [
            np.ones(n),
            [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(reps)],
        ]
    )
    result = {}
    for l in ["en", "zh"]:
        a = draws(p, values[baseline], w, l)
        for m in methods:
            b = draws(p, values[m], w, l)
            v = (b - a)[1:]
            if not np.isfinite(v).all():
                raise ValueError("undefined bootstrap")
            result.setdefault(m, {})[l] = {
                "n": reps,
                "baseline": a[0],
                "challenger": b[0],
                "gain": b[0] - a[0],
                "interval": np.quantile(v, [0.025, 0.975]).tolist(),
            }
    return result
