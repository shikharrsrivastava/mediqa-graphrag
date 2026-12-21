"""Do individual expert ratings or official relative targets help the frozen readout?"""

import json
import sys
from pathlib import Path

import numpy as np

from evidence import uid
from grader import index, read
from phase1.data import examples, kit, manifest
from phase1.probes import decode
from transfer_folds import splits
from transfer_score import measure, panels


def auxiliary(x, y, i, j, prefs, adv, mode):
    # Ridge on panel means plus auxiliary signed pair differences. One group has n items.
    n = x.shape[1]
    dx = x[:, i] - x[:, j]
    if mode == "majority":
        dy = 0.25 * prefs
    elif mode == "relative":
        dy = 0.25 * (adv[:, i] - adv[:, j])
    else:
        dy = y[:, i] - y[:, j]
    weight = np.sqrt(0.25 * n / len(i))
    return np.concatenate((x, weight * dx), 1), np.concatenate((y, weight * dy), 1)


def readout(blocks, folds, mode):
    pred = {}
    for tr, te in folds:
        for keys, features, y, adv, (i, j), prefs in blocks:
            mask = np.array([b[0][0] in tr for b in keys])
            vectors = features.mean(2)
            center = vectors[mask].mean((0, 1))
            scale = np.sqrt(np.mean(np.sum((vectors[mask] - center) ** 2, axis=-1)))
            base = y[mask].mean()
            x = (vectors - center) / scale
            train = y[mask] - base
            if mode in ("individual", "repeated"):
                rats = y.shape[2]
                a = (features[mask] - center) / scale / np.sqrt(rats)
                b = (
                    train
                    if mode == "individual"
                    else np.broadcast_to(train.mean(2, keepdims=True), train.shape)
                )
                b = b / np.sqrt(rats)
            else:
                a, b = auxiliary(
                    x[mask], train.mean(2), i, j, prefs[mask], adv[mask], mode
                )
            a = a.reshape(-1, a.shape[-1])
            w = np.linalg.solve(a.T @ a + np.eye(a.shape[-1]), a.T @ b.ravel())
            for group, z in zip(
                [b for b in keys if b[0][0] in te], base + x[~mask] @ w, strict=True
            ):
                if pred.keys() & set(group):
                    raise ValueError("overlap")
                pred.update(zip(group, np.clip(z, 0, 1), strict=True))
    return pred


def run(root, out):
    rows = read(root / "system.jsonl")
    gold = read(root / "ratings.jsonl")
    _lookup, locked = manifest(rows)
    groups, _ = examples(rows, gold)
    p = panels(rows, gold, root / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    cache = {}
    for file in (out / "pairs").glob("[0-9]*.npz"):
        with np.load(file) as f:
            cache.update(zip(f["ids"], f["mean"], strict=True))
    refs = {}
    for k, r in index(rows).items():
        refs.setdefault(k[:-1], {})[k[-1]] = r["reference"]

    def features(k):
        return [cache[uid((k[2], r))] for _, r in sorted(refs[k].items())]

    blocks = [
        (b, np.array([[features(k) for k in a] for a in b], dtype=float), *rest)
        for b, *rest in p.values()
    ]
    result = {}
    for seed, folds in [(2027, locked), (73, list(splits(rows, 73, True)))]:
        vals = {
            mode: decode(readout(blocks, folds, mode), groups)
            for mode in ["primary", "individual", "repeated", "majority", "relative"]
        }
        with np.load(out / f"pred{seed}.npz") as original:
            np.testing.assert_allclose(
                [vals["primary"][k] for k in keys], original["primary"], atol=1e-8
            )
        result[seed] = {n: measure(p, v, detail=True) for n, v in vals.items()}
        for n, z in result[seed].items():
            print(seed, n, *(np.round(z[l], 5) for l in ("en", "zh")), flush=True)
        np.savez(
            out / f"targets{seed}.npz",
            **{n: [v[k] for k in keys] for n, v in vals.items()},
        )
    (out / "targets.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(kit(sys.argv[1]), Path(sys.argv[2]))
