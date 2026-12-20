"""Read-only baseline audit. Aggregate output only, except optional private review."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import digest, read
from phase1.data import examples, kit, manifest
from transfer_score import measure, panels, unpack


def audit(root, original, strict, review=None):
    rows = read(root / "system.jsonl")
    truth = read(root / "ratings.jsonl")
    lookup, cv = manifest(rows)
    groups, target = examples(rows, truth)
    p = panels(rows, truth, root / "official_scorer.py")
    report = {"held_sizes": [[len({lookup[e] for e in te}), len(te)] for _, te in cv]}
    for name, path, expected in [
        (
            "original",
            original,
            "b64ed623c10e8c33891f2b787a18941aebb963a914c75238fcf93f6425147f9b",
        ),
        (
            "strict",
            strict,
            "d70184c2c90e64dc8f2adbd1d3f6f3b87496ebfebaeeef22b954926bbc84a25a",
        ),
    ]:
        if digest(path) != expected:
            raise ValueError("different OOF artifact")
        pred = unpack(read(path), target)
        scores = measure(p, pred, detail=True)
        report[name] = {l: scores[l] for l in ("en", "zh")}
        samples = defaultdict(list)
        for (l, m), (blocks, y, adv, (i, j), prefs) in sorted(p.items()):
            s = np.array([[pred[k] for k in b] for b in blocks])
            err = s - y.mean(2)
            dec = np.sign(s[:, i] - s[:, j])
            direction = prefs != 0
            report[name][l + "-" + m] = {
                "n": err.size,
                "mae": np.abs(err).mean(),
                "bias": err.mean(),
                "direct_pair_relative": scores[l + "-" + m],
                "tie_rate": (~direction).mean(),
                "predicted_ties": (dec == 0).mean(),
                "tie_recall": (dec[~direction] == 0).mean(),
                "direction_accuracy": (dec[direction] == prefs[direction]).mean(),
                "reversed": ((dec[direction] * prefs[direction]) < 0).mean(),
            }
            for block in blocks:
                for k in block:
                    samples[l, m].append(k)
    selected = []
    used = set()
    # Round robin, maximum absolute panel residual in each stratum not already used.
    for _ in range(3):
        for lm in sorted(samples):
            k = max(
                (x for x in samples[lm] if lookup[x[0]] not in used),
                key=lambda x: (abs(pred[x] - target[x]), x),
            )
            used.add(lookup[k[0]])
            selected.append(k)
    report["sample_size"] = len(selected)
    if review:
        if "private" not in review.resolve().parts:
            raise ValueError("review must be kept private")
        refs = {k: rs for g in groups for k, rs in zip(g.keys, g.refs)}
        with review.open("x") as fp:
            json.dump(
                [
                    [k[1], k[4], round(pred[k], 3), target[k], k[2], refs[k]]
                    for k in selected
                ],
                fp,
                ensure_ascii=False,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in ("kit", "original", "strict"):
        parser.add_argument(f, type=Path)
    parser.add_argument("--review", type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            audit(kit(a.kit), a.original, a.strict, a.review), allow_nan=False, indent=2
        )
    )
