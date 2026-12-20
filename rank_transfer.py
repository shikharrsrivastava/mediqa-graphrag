"""Train symmetric win/tie/loss and cumulative ordinal models on training cases only."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from grader import read
from run_transfer import report
from transfer_folds import splits
from transfer_model import decode, features, quant
from transfer_score import measure, panels


def probability(x, y, q, labels):
    if len(np.unique(y)) < 2:
        return np.tile(np.array(labels) == y[0], (len(q), 1)).astype(float)
    model = LogisticRegression(C=0.001, max_iter=1000).fit(x, y)
    return model.predict_proba(q) @ (model.classes_[:, None] == np.array(labels))


def ranker(X, fit, pairs, target, y):
    # Relative and absolute features, two languages, train-only centering.
    x = (X - X[fit].mean((0, 1))) / np.maximum(1e-5, X[fit].std((0, 1)))
    x = x.clip(-3, 3)
    x = np.concatenate((x, x - x.mean(1, keepdims=True)), axis=2)
    n = x.shape[1]
    i, j = pairs
    # Symmetric decomposition into tie probability and conditional direction.
    # Each pair is seen twice for the conditional model, once per direction.
    h = X.shape[-1]
    diff = x[:, i, :h] - x[:, j, :h]
    train = diff[fit].reshape(-1, h)
    test = diff[~fit].reshape(-1, h)
    z = target[fit].ravel()
    untied = z != 0
    active = probability(abs(train), untied.astype(int), abs(test), [0, 1])[:, 1]
    if untied.any():
        u = train[untied]
        v = z[untied]
        pos = probability(np.r_[u, -u], np.r_[v, -v], test, [-1, 1])[:, 1]
    else:
        pos = np.full(len(test), 0.5)
    win = (active * pos).reshape(-1, len(i))
    loss = (active * (1 - pos)).reshape(-1, len(i))
    score = np.zeros((len(win), n))
    for t, (a, b) in enumerate(zip(i, j)):
        score[:, a] += win[:, t] - loss[:, t]
        score[:, b] -= win[:, t] - loss[:, t]
    score /= n - 1
    # Learn P(y >= .5) and P(y == 1) with each rater equally weighted.
    xt = x[fit].reshape(-1, x.shape[2]).repeat(y.shape[2], axis=0)
    q = x[~fit].reshape(-1, x.shape[2])
    ordinal = sum(
        probability(xt, (y[fit].ravel() >= v).astype(int), q, [0, 1])[:, 1] / 2
        for v in [0.5, 1]
    ).reshape(score.shape)
    return score, ordinal


def run(src, d):
    rows = read(src / "private/system.jsonl")
    p = panels(rows, read(src / "private/ratings.jsonl"), src / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    feat = features(rows, d / "matrix.jsonl")
    match = {(k[0], k[1], k[3]): k for k in feat}

    def vector(k):
        names = ["lex", "style", "sent", "token", "nli"]
        alt = match.get((k[0], "zh" if k[1] == "en" else "en", k[3]), k)
        return np.concatenate([feat[key][name] for key in [k, alt] for name in names])

    vec = {k: vector(k) for k in feat}
    for strict in [False, True]:
        out = d / ("rankstrict" if strict else "rank")
        out.mkdir()
        for seed in [2027, 73]:
            t = time.perf_counter()
            with np.load(
                d / ("family" if strict else "combined") / f"pred{seed}.npz"
            ) as data:
                b = dict(zip(keys, data["submitted_recipe"], strict=True))
            runs = defaultdict(dict)
            raw = {}
            for tr, te in splits(rows, seed, strict):
                for groups, y, _, pairs, prefs in p.values():
                    fit = np.array([g[0][0] in tr for g in groups])
                    x = np.array([[vec[k[:4]] for k in g] for g in groups])
                    z, o = ranker(x, fit, pairs, prefs, y)
                    held = [g for g in groups if g[0][0] in te]
                    B = np.array([[b[k] for k in g] for g in held])
                    eq = B[:, :, None] == B[:, None, :]

                    def pool(v, eq=eq):
                        return (eq @ v[:, :, None])[:, :, 0] / eq.sum(2)

                    def save(name, s, held=held, runs=runs):
                        runs[name].update(
                            zip([k for g in held for k in g], quant(s).ravel())
                        )

                    avg = B.mean(1, keepdims=True)
                    r = pool(z)
                    v = pool(o)
                    delta = 0.3 * (avg - B + 0.16 * (r - r.mean(1, keepdims=True)))
                    offset = 0.12 * (v - v.mean(1, keepdims=True)) + 0.08 * (
                        v.mean(1, keepdims=True) - 0.5
                    )
                    save("ranking", B + delta)
                    save("ordinal", B + 0.3 * (avg - B) + offset)
                    save("rank_ordinal", B + 0.5 * (delta + 0.3 * (avg - B) + offset))
                    raw.update(
                        zip(
                            [k for g in held for k in g],
                            (0.65 * o + 0.35 * (0.5 + 0.3 * z)).ravel(),
                        )
                    )
            runs["independent"] = decode(p, raw)
            runs["submitted_recipe"] = b
            log = {"fit_sec": time.perf_counter() - t, "runs": {}}
            print(strict, seed, log["fit_sec"], flush=True)
            for name, s in runs.items():
                assert set(s) == set(keys)
                start = time.perf_counter()
                metrics = measure(p, s, detail=True)
                elapsed = time.perf_counter() - start
                report(name, metrics, elapsed)
                log["runs"][name] = {"metrics": metrics, "screen_sec": elapsed}
            (out / f"metrics{seed}.json").write_text(json.dumps(log, indent=2))
            np.savez_compressed(
                out / f"pred{seed}.npz",
                **{n: [s[k] for k in keys] for n, s in runs.items()},
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
