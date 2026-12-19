"""Second stage trained on case-disjoint inner predictions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from grader import axes, index, read, render, write
from scoring import options
from screen import cluster, loadmodels


def inputs(models):
    base = models["base"]
    blocks = defaultdict(list)
    for k in base:
        blocks[k[0], k[1], k[4]].append(k)
    features = {}
    for block in blocks.values():
        mat = {n: np.array([[m[k] for k in block]]) for n, m in models.items()}
        preds = dict(options(mat))
        for i, k in enumerate(block):
            a = np.array([preds[n][0, i] for n in ("base", "rich", "both", "trees")])
            r = np.array(
                [preds[n + "rank"][0, i] for n in ("base", "rich", "both", "trees")]
            )
            features[k] = np.r_[a, r]
    refs = {(k[0], k[1], k[3], k[4]): v.mean() for k, v in features.items()}
    result = {}
    for k, v in features.items():

        def signal(l, m):
            z = refs.get((k[0], l, k[3], m), v.mean())
            return z

        q = [signal(k[1], m) for m in axes(k[1]) if m != k[4]]
        other = "en" if k[1] == "zh" else "zh"
        t = [signal(other, m) for m in axes(other)]
        result[k] = np.r_[v * 0.4, v.mean(), q, np.array(t) * 0.65]
    return result


def groups(x, l, m):
    d = defaultdict(list)
    for k in x:
        if k[1] == l and k[4] == m:
            d[k[0]].append(k)
    return list(d.values())


def center(x):
    return x - x.mean(1, keepdims=True)


def estimate(train, held, gold):
    if {k[0] for k in train} & {k[0] for k in held}:
        raise ValueError("Overlapping encounters")
    labels = defaultdict(dict)
    for k, r in gold.items():
        if k[:-1] in train:
            labels[k[:-1]][k[-1]] = r["value"]
    pred = defaultdict(dict)
    for lang in ("en", "zh"):
        for m in axes(lang):
            a, b = groups(train, lang, m), groups(held, lang, m)
            X = np.array([[train[k] for k in g] for g in a])
            Z = np.array([[held[k] for k in g] for g in b])
            R = np.array(
                [[[labels[k][r] for r in sorted(labels[k])] for k in g] for g in a]
            )
            mu = R.mean(2)
            rel = (center(R) / np.maximum(R.std(1, keepdims=True), 1e-8)).mean(2)

            def ridge(x, y, z, reg):
                regressor = Ridge(alpha=reg).fit(x.reshape(-1, x.shape[-1]), y.ravel())
                return regressor.predict(z.reshape(-1, z.shape[-1])).reshape(
                    z.shape[:2]
                )

            orig = Z[:, :, 8]
            for reg in (0.3, 2.0):
                direct = ridge(X, mu, Z, reg)
                adv = ridge(center(X), rel, center(Z), reg)
                mix = 0.5 * direct + 0.5 * orig
                within = center(mix)
                rank = center(adv) * 0.21
                for mode, v in [
                    ("direct", direct),
                    ("blend", mix),
                    ("rank", mix.mean(1, keepdims=True) + 0.5 * (within + rank)),
                    ("relative", mix.mean(1, keepdims=True) + rank),
                ]:
                    for g, values in zip(b, v):
                        pred[mode + str(reg)].update(zip(g, values))
    return pred


def run(folder, inner, seed):
    models = loadmodels(folder)
    full = inputs(models)
    gold = index(read("private/ratings.jsonl"), True)
    ids = sorted({k[0] for k in full})
    values = defaultdict(dict)
    for i, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ids)):
        valid = {ids[j] for j in te}
        train = inputs(loadmodels(Path(inner) / str(i)))
        if {k[0] for k in train} != set(ids) - valid:
            raise ValueError("Inner split mismatch")
        held = {k: v for k, v in full.items() if k[0] in valid}
        for n, p in estimate(train, held, gold).items():
            values[n].update(p)
    return values


def calibrate(rows, models, selected=False):
    from panel_run import RECIPE, combine

    result = {}
    if selected:
        result = {
            k[:-1]: r["value"]
            for k, r in index(combine(rows, models, RECIPE)).items()
            if k[1] == "en" or k[4] == "completeness"
        }
    for lang in ("en", "zh"):
        if selected and lang == "en":
            continue
        for m in axes(lang):
            if selected and m == "completeness":
                continue
            name = "blend0.3"
            gap = (
                0.25
                if m in ("disagree", "relevance")
                else (0.1 if lang == "en" else 0.175)
            )
            if selected:
                gap = {
                    "disagree": 0.2,
                    "completeness": 0.15,
                    "factualaccuracy": 0.25,
                    "overall": 0.2,
                    "relevance": 0.15,
                }[m]
            for block in groups(models[name], lang, m):
                vals = np.array([[models[name][k] for k in block]])
                result.update(zip(block, np.clip(cluster(vals, gap)[0], 0, 1)))
    from offset import shrink

    return shrink(
        render(rows, result),
        {"en": 0.5, "zh": 0.75} if selected else {"en": 1.0, "zh": 1.0},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", required=True)
    p.add_argument("--inner")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--test-panel")
    p.add_argument("--test-template")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.test_panel:
        if not args.test_template or args.inner:
            p.error("Test requires --test-template and no --inner")
        rows = read(args.test_template)
        models = loadmodels(args.test_panel)
        predictions = estimate(
            inputs(loadmodels(args.panel)),
            inputs(models),
            index(read("private/ratings.jsonl"), True),
        )
    else:
        if not args.inner or args.test_template:
            p.error("Development requires --inner and no --test-template")
        rows = read("private/system.jsonl")
        models = loadmodels(args.panel)
        predictions = run(args.panel, args.inner, args.seed)
    models.update(predictions)
    for mode in ("shared", "selected"):
        path = args.out / mode
        path.mkdir(parents=True, exist_ok=False)
        write(path / "prediction.jsonl", calibrate(rows, models, mode == "selected"))
