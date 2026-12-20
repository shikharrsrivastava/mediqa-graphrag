"""Measure panel disagreement, across-case and within-case signal. Descriptive only."""

import json
import sys
from pathlib import Path

import numpy as np

from agreement import bounds
from grader import read
from transfer_score import corr, panels


def assess(p, values):
    result = {}
    for (l, m), (blocks, y, adv, (i, j), prefs) in p.items():
        s = np.array([[values[k] for k in b] for b in blocks])
        r = y.shape[2]
        truth = y.mean(2)
        others = (y.sum(2, keepdims=True) - y) / (r - 1)
        g = prefs == 0
        h = s[:, i] == s[:, j]

        def centered(x):
            return (x - x.mean(1, keepdims=True)).ravel()

        result[l + "-" + m] = {
            "unanimous": np.mean(np.ptp(y, axis=2) == 0),
            "direct_cap": bounds(y.reshape(-1, r)).mean(),
            "peer_vs_rater": corr(y, others),
            "score_vs_rater": corr(y, np.repeat(s, r)),
            "score_vs_mean": corr(truth, s),
            "case_pearson": np.corrcoef(truth.mean(1), s.mean(1))[0, 1],
            "within_pearson": np.corrcoef(centered(truth), centered(s))[0, 1],
            "human_ties": g.mean(),
            "model_ties": h.mean(),
            "tie_recall": h[g].mean(),
            "direction_accuracy_on_non_ties": (np.sign(s[:, i] - s[:, j]) == prefs)[
                ~g
            ].mean(),
        }
    for l in ("en", "zh"):
        sub = [v for k, v in result.items() if k.startswith(l + "-")]
        result[l] = {k: np.mean([v[k] for v in sub]) for k in sub[0]}
    return result


if __name__ == "__main__":
    src, d = map(Path, sys.argv[1:])
    p = panels(
        read(src / "private/system.jsonl"),
        read(src / "private/ratings.jsonl"),
        src / "official_scorer.py",
    )
    keys = [k for g, *_ in p.values() for b in g for k in b]
    results = {}
    for study in ("combined", "family"):
        for seed in (2027, 73):
            with np.load(d / study / f"pred{seed}.npz") as f:
                for n in ("submitted_recipe", "combined"):
                    results[f"{study}_{seed}_{n}"] = assess(
                        p, dict(zip(keys, f[n], strict=True))
                    )
    print(json.dumps(results, indent=2, allow_nan=False))
