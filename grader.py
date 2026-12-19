"""Small, offline MultiRefEval models. Input text is preserved in every output key."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEY = ("encounter_id", "lang", "candidate", "candidate_author_id", "metric", "rater_id")
AXES = ["disagree", "completeness", "factualaccuracy", "overall"]
SCORER = "f7bee98b71ce4fa75830021cdd49b7ca51e276fe616d4163c6588f6213e659f4"


def axes(lang):
    return AXES + (["relevance"] if lang == "zh" else [])


def key(r):
    return tuple(r[k] for k in KEY)


def read(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with open(path, "x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def index(rows, gold=False):
    result, texts = {}, {}
    for r in rows:
        k = key(r)
        if k in result or any(
            v is None or (i != 2 and not str(v).strip()) for i, v in enumerate(k)
        ):
            raise ValueError("Missing or duplicate six-field key")
        e, l, c, a, m, t = k
        if l not in ("en", "zh") or m not in axes(l) or not isinstance(c, str):
            raise ValueError("Unexpected language, metric or candidate")
        if texts.setdefault((e, l, m, a), c) != c:
            raise ValueError("Multiple responses for one author in one comparison")
        if gold and r["value"] not in (0, 0.5, 1):
            raise ValueError("Unexpected human rating scale")
        result[k] = r
    if not result:
        raise ValueError("Empty file")
    return result


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def references(rows):
    # Ordered unique references per candidate across available metrics, excluding copies.
    refs = defaultdict(set)
    for r in rows:
        k = key(r)[:4]
        s = r.get("reference")
        if isinstance(s, str) and norm(s) and norm(s) != norm(k[2]):
            refs[k].add(norm(s))
    return {k: sorted(v) for k, v in refs.items()}


def units(s, lang):
    if lang == "zh":
        return re.findall(r"[\u3400-\u9fff]|[a-z]+|\d+", s)
    return re.findall(r"\w+", s)


def lexical(k, refs):
    lang, c = k[1], norm(k[2])
    tokens = units(c, lang)
    if not tokens:
        return np.zeros(20)
    if not refs:
        raise ValueError(
            "No usable non-self reference. Inspect the system template and reference policy."
        )
    scores = []
    for ref in refs:
        z = units(ref, lang)
        row = []
        for n in (1, 2):

            def grams(x):
                return Counter(zip(*(x[i:] for i in range(n))))

            x, y = grams(tokens), grams(z)
            overlap = sum((x & y).values())
            p = overlap / max(1, sum(x.values()))
            r = overlap / max(1, sum(y.values()))
            row.extend([p, r, 2 * p * r / max(1e-12, p + r)])
        scores.append(row)
    a = np.array(scores)
    return np.r_[
        a.mean(0),
        a.max(0),
        a.std(0),
        np.log1p(len(tokens)),
        len(set(tokens)) / len(tokens),
    ]


def build(rows, judge=None):
    idx = index(rows)
    refs = references(rows)
    extra = {}
    if judge:
        for r in read(judge):
            k = tuple(r[x] for x in KEY[:4])
            if k in extra:
                raise ValueError("Duplicate judge key")
            extra[k] = np.array([r[m] for m in axes(k[1])], float)
            if not np.all((extra[k] >= 0) & (extra[k] <= 1)):
                raise ValueError("Bad judge score")
    cache = {}
    X = {}
    for full in idx:
        k = full[:-1]
        if k[:4] not in cache:
            v = lexical(k, refs.get(k[:4]))
            cache[k[:4]] = (
                np.r_[v, np.pad(extra[k[:4]], (0, 5 - len(extra[k[:4]])))]
                if judge
                else v
            )
        X[k] = cache[k[:4]]
    return X


def group(keys):
    d = defaultdict(list)
    for k in keys:
        d[k[0]].append(k)
    return d


def vote(a, b):
    # Normalize the direction to the rating scale, including for disagree.
    shared = a.keys() & b.keys()
    if not shared:
        raise ValueError("No common raters for candidate pair")
    votes = Counter(int(np.sign(a[t] - b[t])) for t in shared)
    winners = [x for x in votes if votes[x] == max(votes.values())]
    return winners[0] if len(winners) == 1 else 0


def pair_features(x, y):
    return np.r_[x - y, abs(x - y), (x + y) / 2]


def train_pairs(keys, X, Y, alpha):
    features, labels = [], []
    for block in group(keys).values():
        for i, j in combinations(block, 2):
            w = vote(Y[i], Y[j])
            features.extend([pair_features(X[i], X[j]), pair_features(X[j], X[i])])
            labels.extend([w, -w])
    if len(set(labels)) < 2:
        return None
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=1 / alpha, max_iter=1000)
    ).fit(features, labels)


def merge(block, scores, probs, margin):
    # Complete linkage: every cross-pair must support a merge. Never chain weak ties.
    ordered = sorted(block, key=lambda i: scores[i])
    clusters = []
    for i in ordered:
        if clusters and all(
            probs[i, j] >= margin or scores[i] == scores[j] for j in clusters[-1]
        ):
            clusters[-1].append(i)
        else:
            clusters.append([i])
    return {
        i: float(np.mean([scores[j] for j in cluster]))
        for cluster in clusters
        for i in cluster
    }


def predict(X, Y, Z, model, alpha, weight, margin):
    out = {}
    for lang, m in sorted({(i[1], i[4]) for i in Z}):
        tr = [i for i in X if (i[1], i[4]) == (lang, m)]
        te = [i for i in Z if (i[1], i[4]) == (lang, m)]
        if model == "overlap":
            for k in te:
                v = Z[k]
                out[k] = float(
                    dict(
                        disagree=1 - v[2],
                        completeness=v[1],
                        factualaccuracy=v[0],
                        overall=v[2],
                        relevance=v[2],
                    )[m]
                )
            continue
        if model == "judge":
            for k in te:
                out[k] = float(Z[k][20 + axes(lang).index(m)])
            continue
        if not tr:
            raise ValueError("No matching development stratum")
        reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        reg.fit([X[k] for k in tr], [np.mean(list(Y[k].values())) for k in tr])
        point = dict(zip(te, np.clip(reg.predict([Z[k] for k in te]), 0, 1)))
        pairs = train_pairs(tr, X, Y, alpha) if model == "pair" else None
        if pairs is None:
            out.update(point)
            continue
        blocks = group(te)
        ij = [(i, j) for b in blocks.values() for i, j in combinations(b, 2)]
        if not ij:
            out.update(point)
            continue
        pred = pairs.predict_proba([pair_features(Z[i], Z[j]) for i, j in ij])
        gaps, net = {}, Counter()
        for (i, j), v in zip(ij, pred):
            p = defaultdict(float, zip(pairs.classes_, v))
            net[i] += p[1] - p[-1]
            net[j] += p[-1] - p[1]
            gaps[i, j] = gaps[j, i] = p[0] - max(p[-1], p[1])
        for b in blocks.values():
            # Preserve case means as far as clipping permits.
            s = {
                i: float(np.clip(point[i] + weight * net[i] / max(1, len(b) - 1), 0, 1))
                for i in b
            }
            out.update(merge(b, s, gaps, margin))
    return out


def folds(X, n, seed):
    ids = sorted({k[0] for k in X}, key=str)
    for train, test in KFold(n, shuffle=True, random_state=seed).split(ids):
        yield {ids[i] for i in train}, {ids[i] for i in test}


def subset(X, ids):
    return {k: v for k, v in X.items() if k[0] in ids}


def render(rows, values):
    out = []
    for r in rows:
        k = key(r)
        v = float(values[k[:-1]])
        if not 0 <= v <= 1:
            raise ValueError("Invalid prediction")
        out.append(dict(zip(KEY, k), value=v))
    if index(out).keys() != index(rows).keys():
        raise ValueError("Key mismatch")
    return out


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def run(a):
    if a.model == "judge" and not a.judge:
        raise ValueError("Provide --judge")
    if a.alpha <= 0 or not 0 <= a.weight <= 1:
        raise ValueError("Invalid parameters")
    dev, truth = read(a.dev), read(a.gold)
    gold = index(truth, True)
    if gold.keys() != index(dev).keys():
        raise ValueError("Gold and template keys differ")
    Y = defaultdict(dict)
    for k, r in gold.items():
        Y[k[:-1]][k[-1]] = float(r["value"])
    X = build(dev, a.judge)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    options = (a.model, a.alpha, a.weight, a.margin)
    manifest = {
        "settings": vars(a),
        "files": {
            p: digest(p)
            for p in (a.dev, a.gold, a.test, a.judge, a.test_judge, __file__)
            if p
        },
        "folds": [],
    }
    if a.test:
        if bool(a.judge) != bool(a.test_judge):
            raise ValueError("Need matching judge files")
        rows = read(a.test)
        Z = build(rows, a.test_judge)
        if set(group(Z)) & set(group(X)):
            raise ValueError("Overlapping encounter IDs")
        scores = predict(X, Y, Z, *options)
    else:
        scores = {}
        rows = dev
        for train, test in folds(X, a.folds, a.seed):
            manifest["folds"].append(sorted(test, key=str))
            scores.update(
                predict(subset(X, train), subset(Y, train), subset(X, test), *options)
            )
    path = out / "prediction.jsonl"
    write(path, render(rows, scores))
    manifest["prediction_sha256"] = digest(path)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if a.scorer and not a.test:
        if digest(a.scorer) != SCORER:
            raise ValueError("Scorer revision changed. Review before running.")
        result = out / "scores.json"
        with open(out / "scorer.log", "w") as log:
            subprocess.run(
                [sys.executable, a.scorer, a.gold, str(path), str(result)],
                stdout=log,
                check=True,
            )
        d = json.loads(result.read_text())
        for l in ("en", "zh"):
            parts = [
                d["ALL-" + l + "-ALL-" + x]
                for x in (
                    "False-mean",
                    "pairwise_accuracy",
                    "relativegroupadv-mean",
                    "3scoring-mean",
                )
            ]
            if not np.isfinite(parts).all() or min(parts) < -1:
                raise ValueError(
                    "Undefined metric. Inspect constant scores and scorer.log"
                )
            print(
                l,
                "direct / pair / advantage / composite",
                *[round(v, 5) for v in parts],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dev", "gold", "out"):
        p.add_argument("--" + arg, required=True)
    for arg in ("test", "judge", "test-judge", "scorer"):
        p.add_argument("--" + arg)
    p.add_argument(
        "--model", choices=["overlap", "judge", "ridge", "pair"], default="pair"
    )
    p.add_argument("--alpha", type=float, default=40)
    p.add_argument("--weight", type=float, default=0.12)
    p.add_argument("--margin", type=float, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=2027)
    run(p.parse_args())
