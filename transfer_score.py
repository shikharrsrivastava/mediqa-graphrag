"""Development screen for repeated folds. Verify finalists with the public scorer."""

from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau, rankdata

from grader import axes, index, vote


def corr(x, y):
    x, y = x.ravel(), y.ravel()
    if not np.ptp(y):
        return np.nan
    return (
        np.corrcoef(x, y)[0, 1]
        + np.corrcoef(rankdata(x), rankdata(y))[0, 1]
        + kendalltau(x, y).statistic
    ) / 3


def relative(y):
    return (y - y.mean(1, keepdims=True)) / np.maximum(1.0e-12, y.std(1, keepdims=True))


def panels(rows, truth, scorer):
    import runpy

    from compare import relative as official_relative
    from grader import SCORER, digest

    if digest(scorer) != SCORER:
        raise ValueError("scorer changed")
    gold = index(truth, True)
    if index(rows).keys() != gold.keys():
        raise ValueError("template mismatch")
    target = official_relative(
        gold, runpy.run_path(str(scorer))["_relativegroup_advantages"], True
    )
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for k in index(rows):
        r = gold[k]
        groups[k[1], k[4]][k[0]][k[:-1]][k[-1]] = float(r["value"])
    out = {}
    for lm, byid in groups.items():
        blocks = [byid[e] for e in sorted(byid)]
        for b in blocks:
            assert all(set(t) == set(next(iter(b.values()))) for t in b.values())
        y = np.asarray(
            [[[a[t] for t in sorted(a)] for a in b.values()] for b in blocks]
        )
        pairs = np.triu_indices(y.shape[1], 1)
        prefs = np.array(
            [
                [vote(list(b.values())[i], list(b.values())[j]) for i, j in zip(*pairs)]
                for b in blocks
            ]
        )
        out[lm] = (
            [list(b) for b in blocks],
            y,
            np.array([[target[k] for k in b] for b in blocks]),
            pairs,
            prefs,
        )
    return out


def measure(panels, values, which=None, detail=False):
    results = {}
    for lang in ["en", "zh"]:
        d = []
        p = []
        r = []
        for axis in axes(lang):
            blocks, y, adv, (i, j), prefs = panels[lang, axis]
            s = np.asarray([[values[k] for k in block] for block in blocks])
            if which is not None:
                s, y, adv, prefs = [z[which] for z in [s, y, adv, prefs]]
            d.append(corr(y, np.repeat(s, y.shape[2])))
            p.append(np.sign(s[:, i] - s[:, j]) == prefs)
            r.append(corr(adv, relative(s)))
            if detail:
                results[lang + "-" + axis] = [d[-1], p[-1].mean(), r[-1]]
        z = [np.mean(d), np.concatenate(p, axis=1).mean(), np.mean(r)]
        results[lang] = z + [np.mean(z)]
    return {
        k: [float(x) if np.isfinite(x) else -100.0 for x in v]
        for k, v in results.items()
    }


def unpack(rows, keys):
    out = {}
    for k, r in index(rows).items():
        v = float(r["value"])
        if out.setdefault(k[:-1], v) != v or not 0 <= v <= 1:
            raise ValueError("bad scores")
    if set(out) != set(keys):
        raise ValueError("mismatched predictions")
    return out
