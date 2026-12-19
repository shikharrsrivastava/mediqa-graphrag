"""Fold-local n-gram control. Use reference overlap plus candidate and reference wording."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from calibrate import pool
from experiment import evaluate, grouped
from grader import SCORER, build, digest, index, read, references, render, write


def fit_predict(train, test, x, y, refs):
    a = [k for k in x if k[0] in train]
    b = [k for k in x if k[0] in test]
    # One training document per answer, irrespective of rater and metric counts.
    corpus = {k[:4] for k in a}
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=3,
        sublinear_tf=True,
        max_features=35000,
    )
    vec.fit([k[2] for k in sorted(corpus, key=str)])
    scale = StandardScaler().fit([x[k] for k in a])

    def matrix(keys):
        c = vec.transform([k[2] for k in keys])
        r = vec.transform([" ".join(refs[k[:4]]) for k in keys])
        numeric = csr_matrix(scale.transform([x[k] for k in keys]).clip(-4, 4) * 0.25)
        return hstack([c, r, numeric], format="csr")

    tr, te = matrix(a), matrix(b)
    out = {}
    for m in sorted(set(k[4] for k in b)):
        i = [i for i, k in enumerate(a) if k[4] == m]
        j = [j for j, k in enumerate(b) if k[4] == m]
        reg = Ridge(alpha=3, solver="lsqr").fit(tr[i], [y[a[t]] for t in i])
        out.update(zip([b[t] for t in j], np.clip(reg.predict(te[j]), 0, 1)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gap", type=float, default=0.095)
    args = p.parse_args()
    assert digest("official_scorer.py") == SCORER
    rows = read("private/system.jsonl")
    ratings = index(read("private/ratings.jsonl"), True)
    if ratings.keys() != index(rows).keys():
        raise ValueError("Key mismatch")
    labels = defaultdict(list)
    for k, v in ratings.items():
        labels[k[:-1]].append(v["value"])
    y = {k: np.mean(v) for k, v in labels.items()}
    ids = {k[0]: k[0] for k in y}
    splits = list(grouped(ids, 5, args.seed))
    target = rows
    if args.test:
        target = read(args.test)
        test = {k[0] for k in index(target)}
        if test & set(ids):
            raise ValueError("Overlapping cases")
        splits = [(set(ids), test)]
        rows = rows + target
    x = build(rows)
    refs = references(rows)
    out = {}
    for l in ["en", "zh"]:
        features = {k: v for k, v in x.items() if k[1] == l}
        for train, test in splits:
            out.update(fit_predict(train, test, features, y, refs))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "prediction.jsonl", pool(render(target, out), args.gap))
    if not args.test:
        summary = evaluate("official_scorer.py", "private/ratings.jsonl", args.out)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
