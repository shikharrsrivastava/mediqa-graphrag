"""Fixed-prediction paired bootstrap. Each resampling unit is a connected text group."""

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

from grader import read
from transfer_folds import families
from transfer_score import measure, panels, relative


def native(so):
    lib = ctypes.CDLL(str(Path(so).resolve()))
    D = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    I = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.calc.argtypes = [ctypes.c_int] * 3 + [D, D, I, I, D, D]
    lib.calc.restype = None

    def calc(x, y, w):
        x, y = [
            np.ascontiguousarray(a, dtype="d").reshape(len(w[0]), -1) for a in [x, y]
        ]
        if x.shape != y.shape:
            raise ValueError("shape mismatch")
        i, j = [
            np.unique(a.ravel(), return_inverse=True)[1].astype("i") for a in [x, y]
        ]
        out = np.empty(len(w))
        lib.calc(len(w), *x.shape, x, y, i, j, np.ascontiguousarray(w, dtype="d"), out)
        return out

    return calc


def sample(p, rows, draws):
    groups = families(rows)
    ids = sorted(groups)
    assert all([b[0][0] for b in blocks] == ids for blocks, *_ in p.values())
    _, ind = np.unique([groups[e] for e in ids], return_inverse=True)
    n = ind.max() + 1
    masses = np.random.default_rng(8027).multinomial(n, [1 / n] * n, size=draws)
    w = np.vstack([np.ones(len(ids)), masses[:, ind]])
    print("text groups", n, "largest", np.bincount(ind).max(), flush=True)
    return w


def evaluate(calc, p, vals, w, l):
    ds = []
    rs = []
    num = 0
    den = 0
    for (lang, m), (blocks, y, adv, (i, j), prefs) in p.items():
        if l != lang:
            continue
        s = np.asarray([[vals[k] for k in b] for b in blocks])
        ds.append(calc(y, np.repeat(s, y.shape[-1], axis=1), w))
        rs.append(calc(adv, relative(s), w))
        num += w @ (np.sign(s[:, i] - s[:, j]) == prefs).sum(1)
        den += w.sum(1) * len(i)
    z = np.array([np.mean(ds, axis=0), num / den, np.mean(rs, axis=0)])
    return np.vstack([z, z.mean(0)])


def summarize(a, b):
    diff = b - a
    point = diff[0]
    boot = diff[1:]
    if not np.all(np.isfinite(diff)):
        if not np.isfinite(point):
            raise ValueError("undefined point estimate")
        # No imputation or silent exclusion of constant-score resamples.
        return {
            "base": a[0],
            "candidate": b[0],
            "delta": point,
            "n": len(boot),
            "undefined": int((~np.isfinite(boot)).sum()),
            "ci": None,
            "p": None,
            "mean_delta": None,
        }
    # Two-sided null-centered paired bootstrap. No assumption of independent folds.
    exceed = (np.abs(boot - point) >= abs(point)).sum()
    return {
        "base": a[0],
        "candidate": b[0],
        "delta": point,
        "mean_delta": boot.mean(),
        "n": len(boot),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "p": (1 + int(exceed)) / (len(boot) + 1),
    }


def main():
    root, d, so, out = map(Path, sys.argv[1:5])
    studies = sys.argv[5:] or [
        "combined:combined",
        "family:combined",
        "refine_other:pool_late",
    ]
    t = time.perf_counter()
    calc = native(so)
    rows = read(root / "private/system.jsonl")
    p = panels(rows, read(root / "private/ratings.jsonl"), root / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    w = sample(p, rows, 5000)
    # Check multiplicity and exact ranks against an explicit row expansion.
    checked = False
    result = {}
    for spec in studies:
        folder, method, *ref = spec.split(":")
        base = ref[0] if ref else "submitted_recipe"
        paired = {"en": [], "zh": []}
        result[spec] = {}
        for seed in [2027, 73]:
            with np.load(d / folder / f"pred{seed}.npz") as data:
                vals = [dict(zip(keys, data[n], strict=True)) for n in (base, method)]
            for lang in ["en", "zh"]:
                a, b = [evaluate(calc, p, v, w, lang) for v in vals]
                for v, res in zip(vals, [a, b]):
                    np.testing.assert_allclose(
                        res[:, 0], measure(p, v)[lang], atol=1e-8
                    )
                    if not checked:
                        for r in [1, 3, 5]:
                            idx = np.repeat(np.arange(w.shape[1]), w[r].astype(int))
                            np.testing.assert_allclose(
                                res[:, r], measure(p, v, idx)[lang], atol=1e-8
                            )
                checked = True
                paired[lang].append((a, b))
                details = {
                    n: summarize(x, y)
                    for n, x, y in zip(
                        ["direct", "pair", "relative", "composite"], a, b
                    )
                }
                result[spec][f"{seed}_{lang}"] = details
                print(
                    spec,
                    seed,
                    lang,
                    details["composite"],
                    round(time.perf_counter() - t, 1),
                    flush=True,
                )
                out.write_text(json.dumps(result, indent=2, allow_nan=False))
        for lang, entries in paired.items():
            a, b = np.mean(entries, axis=0)
            result[spec]["mean_" + lang] = {
                n: summarize(x, y)
                for n, x, y in zip(["direct", "pair", "relative", "composite"], a, b)
            }
        out.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
