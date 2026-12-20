"""Does keeping the right expert attached to each reference help? Development only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence import uid
from grader import key, norm, read, references, units
from run_transfer import report
from transfer_folds import splits
from transfer_model import quant
from transfer_score import measure, panels, unpack


def lexical(a, b, lang):
    x, y = units(a, lang), units(b, lang)
    vals = []
    for n in [1, 2]:

        def grams(x, n=n):
            return Counter(zip(*(x[i:] for i in range(n))))

        v, w = grams(x), grams(y)
        count = sum((v & w).values())
        vals.extend([count / max(1, v.total()), count / max(1, w.total())])
    return [*vals, np.log1p(len(x)), np.log1p(len(y))]


def paired_features(rows, nli, token):
    # Ensure the same source order as frozen evidence.collect.
    table = defaultdict(list)
    for h, a, b in read(nli):
        table[h].append([a, b])
    late = {h: dict(x) for h, x in read(token)}
    bysource = {}
    for k, rs in references(rows).items():
        h = uid(k)
        for text, v in zip(sorted(rs, key=len), table[h], strict=True):
            bysource[k, text] = np.r_[
                lexical(norm(k[2]), text, k[1]), v, late[h][uid(text)]
            ]
    out = {}
    for r in rows:
        k = key(r)
        out[(*k[:4], k[-1])] = bysource[k[:4], norm(r["reference"])]
    return out


def aligned(rows, p, f, base, schedule):
    raters = defaultdict(set)
    for r in rows:
        k = key(r)
        raters[k[0], k[1], k[4]].add(k[-1])
    arms = defaultdict(dict)
    for (l, m), (blocks, y, *_) in p.items():
        who = [sorted(raters[g[0][0], l, m]) for g in blocks]
        x = np.asarray(
            [[[f[(*k[:4], u)] for u in w] for k in g] for w, g in zip(who, blocks)]
        )
        old = np.array([[base[k] for k in g] for g in blocks])
        ids = np.array(who)
        for tr, te in schedule:
            a = np.array([g[0][0] in tr for g in blocks])
            if any(g[0][0] not in te for g, fit in zip(blocks, a) if not fit):
                raise ValueError("unexpected encounter")
            z = (x - x[a].mean((0, 1, 2))) / np.maximum(x[a].std((0, 1, 2)), 1.0e-5)
            z = z.clip(-3, 3)
            z = np.concatenate([z, z - z.mean(1, keepdims=True)], axis=-1)
            truth = y[a]
            # Estimate strictness relative to colleagues on exactly the same answers.
            effects = np.zeros_like(y)
            for u in np.unique(ids[a]):
                at = ids[a] == u
                effect = (truth - truth.mean(2, keepdims=True)).mean(1)[at].sum() / (
                    at.sum() + 10
                )
                effects += effect * (ids == u)[:, None, :]
            yfit = truth - effects[a]

            def ridge(features, target, weight=0.9, a=a):
                fit = features[a].reshape(-1, features.shape[-1])
                centered = target.ravel() - target.mean()
                coef = np.linalg.solve(
                    fit.T @ fit + weight * len(fit) * np.eye(fit.shape[1]),
                    fit.T @ centered,
                )
                return features[~a] @ coef

            ref = ridge(z, yfit)
            # Negative control. Compare the exact same references against shifted rater labels.
            wrong = ridge(z, np.roll(yfit, 1, axis=2))
            pooled = ridge(z.mean(2), yfit.mean(2))
            v = old[~a]
            eq = v[:, :, None] == v[:, None, :]

            def store(name, adjust, offset, eq=eq, v=v, blocks=blocks, a=a):
                move = (eq @ adjust[:, :, None])[:, :, 0] / eq.sum(2)
                result = quant(v + 0.13 * move + 0.35 * offset)
                for group, s in zip(
                    [g for g, fit in zip(blocks, a) if not fit], result, strict=True
                ):
                    arms[name].update(zip(group, s))

            shift = effects[~a].mean(2)
            store("pooled", pooled, shift)
            store("shifted", wrong.mean(2), shift)
            store("aligned", ref.mean(2), shift)
            store("no_panel", ref.mean(2), 0.0)
    return arms


def run(a):
    source = a.project / "private"
    rows = read(source / "system.jsonl")
    p = panels(rows, read(source / "ratings.jsonl"), a.project / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    t = perf_counter()
    f = paired_features(rows, source / "nli.jsonl", a.cache / "token.jsonl")
    print("feature seconds", perf_counter() - t, flush=True)
    a.out.mkdir(exist_ok=False, parents=True)
    for seed in [2027, 73]:
        print("seed", seed, flush=True)
        b = unpack(read(a.project / f"runs/aug{seed}/bilingual/prediction.jsonl"), keys)
        t = perf_counter()
        scores = aligned(rows, p, f, b, list(splits(rows, seed)))
        elapsed = perf_counter() - t
        log = {"fit_sec": elapsed, "runs": {}}
        for n, m in scores.items():
            start = perf_counter()
            z = measure(p, m, detail=True)
            dt = perf_counter() - start
            report(n, z, dt)
            log["runs"][n] = {"metrics": z, "screen_sec": dt}
        (a.out / f"metrics{seed}.json").write_text(json.dumps(log, indent=2))
        scores["submitted_recipe"] = b
        np.savez_compressed(
            a.out / f"pred{seed}.npz",
            **{n: [m[k] for k in keys] for n, m in scores.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["project", "cache", "out"]:
        p.add_argument(n, type=Path)
    run(p.parse_args())
