"""Fixed frozen-encoder CPU comparisons. All caches and scores per example stay private."""

import json
import sys
from pathlib import Path

import numpy as np

from evidence import uid
from grader import digest, read
from phase1.data import examples, kit, manifest
from phase1.model import ties
from transfer_folds import splits
from transfer_model import quant
from transfer_score import measure, panels, unpack


def features(path, groups, blank=False):
    data = {}
    for fp in path.glob("[0-9]*.npz"):
        with np.load(fp) as f:
            for h, a, b in zip(f["ids"], f["mean"], f["cls"], strict=True):
                if h in data:
                    raise ValueError("duplicate batch")
                data[h] = np.stack([a, b]).astype(float)
    out = {}
    for g in groups:
        for k, refs in zip(g.keys, g.refs, strict=True):
            z = np.mean([data[uid((k[2], "" if blank else r))] for r in refs], axis=0)
            if not np.array_equal(out.setdefault(k[:4], z), z):
                raise ValueError("panel changed by metric")
    return out


def transform(a, pair):
    # Within a complete group, the signed-pair penalty is scaled centered MSE.
    n = a.shape[1]
    return a + (np.sqrt(1 + 2 * pair * n / (n - 1)) - 1) * (
        a - a.mean(1, keepdims=True)
    )


def design(x, y, train, pair):
    center = x[train].mean((0, 1))
    scale = np.sqrt(np.mean(np.sum((x[train] - center) ** 2, axis=-1)))
    if scale <= 0:
        raise ValueError("constant train features")
    x = (x - center) / scale
    intercept = y[train].mean()
    a = transform(x[train], pair).reshape(-1, x.shape[-1])
    b = transform(y[train] - intercept, pair).ravel()
    return a.T @ a, a.T @ b, x[~train], intercept


def predict(blocks, folds, pair=0.25, shared=False):
    out = {}
    for tr, te in folds:
        parts = []
        for keys, x, y in blocks:
            mask = np.array([b[0][0] in tr for b in keys])
            if any(
                b[0][0] not in (tr if train else te) for b, train in zip(keys, mask)
            ):
                raise ValueError("fold mismatch")
            held = [b for b, t in zip(keys, mask) if not t]
            parts.append((*design(x, y, mask, pair), held))
        if shared:
            a = sum(p[0] for p in parts)
            w = np.linalg.solve(a + np.eye(len(a)), sum(p[1] for p in parts))
        for a, b, x, c, held in parts:
            if not shared:
                w = np.linalg.solve(a + np.eye(len(a)), b)
            for keys, z in zip(held, c + x @ w, strict=True):
                if out.keys() & set(keys):
                    raise ValueError("duplicate key")
                out.update(zip(keys, np.clip(z, 0, 1), strict=True))
    return out


def decode(raw, groups, factor=1):
    values = {}
    for g in groups:
        v = np.array([raw[k] for k in g.keys])
        # Rescale the distances only for deciding which scores share a bin.
        m = v.mean()
        merged = ties((v - m) * factor, len(g.refs[0]))
        values.update(zip(g.keys, quant(m + np.array(merged) / factor), strict=True))
    return values


def audit(p, vals):
    out = {}
    for (lang, m), (blocks, y, adv, (i, j), pref) in p.items():
        means = y.sum(-1)
        direction = np.sign(means[:, i] - means[:, j])
        r = {
            "pairs": pref.size,
            "gold_ties": int((pref == 0).sum()),
            "ties_with_different_panel_means": int(
                ((pref == 0) & (direction != 0)).sum()
            ),
            "non_ties_missed_by_mean": int(((pref != 0) & (direction != pref)).sum()),
        }
        for name, s in vals.items():
            scores = np.array([[s[k] for k in b] for b in blocks])
            r[name] = {
                "ties": int((scores[:, i] == scores[:, j]).sum()),
                "all_tied": int((np.ptp(scores, 1) == 0).sum()),
            }
        out[lang + "-" + m] = r
    return out


def run(root, prior, out):
    rows = read(root / "system.jsonl")
    gold = read(root / "ratings.jsonl")
    lookup, locked = manifest(rows)
    groups, targets = examples(rows, gold)
    p = panels(rows, gold, root / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    feat = features(out / "pairs", groups)
    blank = features(out / "blank", groups, True)
    expected = {
        2027: "d70184c2c90e64dc8f2adbd1d3f6f3b87496ebfebaeeef22b954926bbc84a25a",
        73: "a7c33d3956edd1a13a194f6427eb74384ec1b2ba83bda5459abfef5a137a4103",
    }
    if any(digest(prior / f"strict{s}.jsonl") != h for s, h in expected.items()):
        raise ValueError("wrong strict baseline")
    result = {}
    for seed, folds in [(2027, locked), (73, list(splits(rows, 73, True)))]:
        for tr, te in folds:
            if {lookup[e] for e in tr} & {lookup[e] for e in te}:
                raise ValueError("overlap")
        vals = {"submitted_recipe": unpack(read(prior / f"strict{seed}.jsonl"), keys)}
        for name, f, h, pair, shared in [
            ("primary", feat, 0, 0.25, False),
            ("blank", blank, 0, 0.25, False),
            ("cls", feat, 1, 0.25, False),
            ("shared", feat, 0, 0.25, True),
            ("mse", feat, 0, 0, False),
        ]:
            blocks = [
                (
                    b,
                    np.array([[f[k[:4]][h] for k in a] for a in b]),
                    np.array([[targets[k] for k in a] for a in b]),
                )
                for b, *_ in p.values()
            ]
            raw = predict(blocks, folds, pair, shared)
            if set(raw) != set(keys):
                raise ValueError("coverage")
            vals[name] = decode(raw, groups)
            if name == "primary":
                np.save(out / f"raw{seed}.npy", [raw[k] for k in keys])
                vals["continuous"] = dict(zip(keys, quant([raw[k] for k in keys])))
                vals["half_scale"] = decode(raw, groups, 0.5)
                vals["double_scale"] = decode(raw, groups, 2.0)
        result[seed] = {
            "scores": {n: measure(p, v, detail=True) for n, v in vals.items()},
            "diagnostics": audit(p, vals),
        }
        for n, z in result[seed]["scores"].items():
            print(seed, n, *(np.round(z[l], 5) for l in ["en", "zh"]), flush=True)
        np.savez(
            out / f"pred{seed}.npz",
            **{n: [v[k] for k in keys] for n, v in vals.items()},
        )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(kit(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
