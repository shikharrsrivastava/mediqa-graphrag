"""Paired case bootstrap for two complete runs, conditional on fitted predictions."""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

from grader import KEY, SCORER, digest, index, read, vote


def relative(rows, normalize, gold=False):
    # Match the pinned pandas implementation exactly, including float tie behaviour.
    cols = list(KEY[:-1])
    groups = ["encounter_id", "lang", "metric"]
    df = pd.DataFrame(list(rows.values()))
    if gold:
        df = (
            normalize(df, groups + ["rater_id"])
            .groupby(cols)["value"]
            .mean()
            .reset_index()
        )
    else:
        df = normalize(df.drop_duplicates(subset=cols), groups)
    return {
        tuple(r[:-1]): r[-1]
        for r in df[cols + ["value"]].itertuples(index=False, name=None)
    }


def features_by_case(gold, models, lang, advantages):
    blocks = defaultdict(lambda: defaultdict(dict))
    for k, r in gold.items():
        if k[1] == lang:
            blocks[k[0], k[4]][k[:-1]][k[-1]] = r["value"]
    values = []
    for model in models:
        a = {}
        for k, r in model.items():
            v = float(r["value"])
            if not np.isfinite(v) or a.setdefault(k[:-1], v) != v:
                raise ValueError("Require finite identical outputs across raters")
        values.append(a)
    chunks = defaultdict(list)
    for (case, m), Y in blocks.items():
        direct = [
            [v] + [a[k] for a in values] for k, ys in Y.items() for v in ys.values()
        ]
        rel = [[d[k] for d in advantages] for k in Y]
        pairs = [
            [vote(Y[i], Y[j])] + [np.sign(a[i] - a[j]) for a in values]
            for i, j in combinations(Y, 2)
        ]
        chunks[m].append(
            (case, np.array(direct), np.array(rel), np.array(pairs).reshape(-1, 3))
        )
    return chunks


def corr(mat):
    def cos(x):
        x = x - x.mean(axis=0)
        x = x / np.linalg.norm(x, axis=0)
        return x[:, 0] @ x[:, 1:]

    return (
        cos(mat)
        + cos(rankdata(mat, axis=0))
        + np.array([kendalltau(mat[:, 0], mat[:, i]).statistic for i in (1, 2)])
    ) / 3


def score(chunks, counts):
    direct, adv, pairs = [], [], []
    for m, block in chunks.items():
        sampled = [b for b in block for _ in range(counts[b[0]])]
        if not sampled:
            return np.full((4, 2), np.nan)
        direct.append(corr(np.vstack([b[1] for b in sampled])))
        adv.append(corr(np.vstack([b[2] for b in sampled])))
        pairs.extend(b[3] for b in sampled)
    pairs = np.vstack(pairs)
    a = [
        np.mean(direct, axis=0),
        (pairs[:, 1:] == pairs[:, 0, None]).mean(axis=0),
        np.mean(adv, axis=0),
    ]
    return np.vstack([*a, np.mean(a, axis=0)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gold")
    p.add_argument("--scorer", required=True)
    p.add_argument("baseline")
    p.add_argument("challenger")
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--families", help="Same case-family mapping used for training")
    p.add_argument(
        "--sensitivity-template",
        help="Report sensitivity after excluding encounters with repeated text",
    )
    p.add_argument(
        "--summary",
        type=Path,
        help="Write aggregate paired intervals to a new JSON file",
    )
    args = p.parse_args()
    summary = {}
    omit = set()
    if args.sensitivity_template:
        from leakage import audit

        omit = {
            e
            for edges in audit(read(args.sensitivity_template)).values()
            for pair in edges
            for e in pair
        }
        if args.families:
            p.error("Sensitivity analysis uses raw encounter IDs")
    lookup = json.loads(Path(args.families).read_text()) if args.families else None
    gold = index(read(args.gold), True)
    models = [
        index(read(Path(d) / "prediction.jsonl"))
        for d in (args.baseline, args.challenger)
    ]
    if any(x.keys() != gold.keys() for x in models):
        raise ValueError("Unmatched keys")
    if digest(args.scorer) != SCORER:
        raise ValueError("Review the scorer revision")
    normalize = runpy.run_path(args.scorer)["_relativegroup_advantages"]
    advantages = [relative(gold, normalize, True)] + [
        relative(m, normalize) for m in models
    ]
    for lang in ["en", "zh"]:
        chunks = features_by_case(gold, models, lang, advantages)
        if lookup is not None:
            chunks = {
                m: [(lookup[str(e)], x, y, z) for e, x, y, z in block]
                for m, block in chunks.items()
            }
        ids = sorted({b[0] for block in chunks.values() for b in block}, key=str)
        full = score(chunks, Counter(ids))
        for i, d in enumerate([args.baseline, args.challenger]):
            official = json.loads((Path(d) / "scores.json").read_text())
            expected = [
                official["ALL-" + lang + "-ALL-" + k]
                for k in (
                    "False-mean",
                    "pairwise_accuracy",
                    "relativegroupadv-mean",
                    "3scoring-mean",
                )
            ]
            if not np.allclose(full[:, i], expected, atol=1e-6, rtol=0):
                raise ValueError(
                    "Local and official summaries differ. Use official results and inspect ties."
                )
        print(lang, "A / B / B-A")
        for name, row in zip(["direct", "pair", "relative", "composite"], full):
            print(name, *np.round([*row, row[1] - row[0]], 5))
        for m, block in chunks.items():
            q = np.vstack([b[3] for b in block])
            print(m, "tie rates gold / A / B", np.round((q == 0).mean(axis=0), 4))
        if args.sensitivity_template:
            rest = Counter(set(ids) - omit)
            if not rest:
                raise ValueError("No remaining encounters")
            print("No shared text", len(rest), np.round(score(chunks, rest)[3], 6))
        rng = np.random.default_rng(2027)
        draws = []
        for _ in range(args.draws):
            counts = Counter(ids[i] for i in rng.integers(len(ids), size=len(ids)))
            v = score(chunks, counts)[3]
            if np.isfinite(v).all():
                draws.append(v[1] - v[0])
        print("finite draws", len(draws), "of", args.draws)
        if draws:
            low, high = np.quantile(draws, [0.025, 0.975])
            print("B-A percentile 95% interval", np.array([low, high]))
            summary[lang] = dict(
                a=float(full[3, 0]),
                b=float(full[3, 1]),
                draws=len(draws),
                low=float(low),
                high=float(high),
            )
    if args.summary:
        with args.summary.open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
