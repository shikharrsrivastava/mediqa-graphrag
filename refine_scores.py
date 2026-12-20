"""Exploratory diagnosis of agreement, scale and tie decisions on cached grades."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import key, read
from run_transfer import report
from transfer_folds import splits
from transfer_model import quant
from transfer_score import measure, panels


def diagnostic(panel, b):
    out = {}
    for (l, m), (groups, y, *_) in panel.items():
        a = np.array([[b[k] for k in g] for g in groups])
        t = y.mean(2)

        def decompose(x):
            return [x.mean(1), (x - x.mean(1, keepdims=True)).ravel()]

        corr = []
        for x, z in zip(decompose(a), decompose(t)):
            corr.append(
                {
                    "correlation": np.corrcoef(x, z)[0, 1],
                    "prediction_sd": x.std(),
                    "target_sd": z.std(),
                }
            )
        out[l + "-" + m] = corr
    return out


def prior(rows, panel, seed, strict):
    raters = defaultdict(set)
    for r in rows:
        k = key(r)
        raters[k[0], k[1], k[4]].add(k[-1])
    prior = {}
    for tr, te in splits(rows, seed, strict):
        for (l, m), (groups, y, *_) in panel.items():
            biases = defaultdict(list)
            for g, v in zip(groups, y):
                e = g[0][0]
                if e not in tr:
                    continue
                # Remove the case mean before measuring each rater's severity.
                for t, val in zip(sorted(raters[e, l, m]), v.mean(0) - v.mean()):
                    biases[t].append(val)
            for g in groups:
                e = g[0][0]
                if e in te:
                    prior[e, l, m] = np.mean(
                        [
                            sum(biases[t]) / (len(biases[t]) + 10)
                            for t in sorted(raters[e, l, m])
                        ]
                    )
    return prior


def variants(panel, base, margin, bias, raw=None):
    out = defaultdict(dict)
    for (l, m), (blocks, *_) in panel.items():
        B = np.array([[base[k] for k in g] for g in blocks])
        D = np.array([[margin[k] for k in g] for g in blocks]) - B
        mean = B.mean(1, keepdims=True)
        adj = np.array([bias[g[0][0], l, m] for g in blocks])[:, None]
        keys = [k for g in blocks for k in g]

        def save(name, u, keys=keys):
            out[name].update(zip(keys, quant(u).ravel()))

        save("panel_severity", B + 0.35 * adj)
        save("half_case", B - 0.5 * (mean - 0.5))
        save("double_case", B + (mean - 0.5))
        save("sentence_double", B + 2 * D)
        save("sentence_case", B + D.mean(1, keepdims=True))
        save("sentence_within", B + D - D.mean(1, keepdims=True))
        if raw is not None:
            for name, z in raw.items():
                v = np.array([[z[k] for k in g] for g in blocks])
                # Pool all members of each original predicted tie.
                equal = B[:, :, None] == B[:, None, :]
                target = (equal @ v[:, :, None])[:, :, 0] / equal.sum(2)
                a = 0.49 * (target - v.mean(1, keepdims=True))
                save(
                    "pool_" + name,
                    B + 0.3 * (a - B + mean) + 0.09 * (v.mean(1, keepdims=True) - 0.5),
                )
                save("case_" + name, B + 0.12 * (v.mean(1, keepdims=True) - 0.5))
    return out


def run(a):
    src = a.project / "private"
    rows = read(src / "system.jsonl")
    p = panels(rows, read(src / "ratings.jsonl"), a.project / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    a.out.mkdir(exist_ok=False, parents=True)
    for seed in a.seeds:
        t = time.perf_counter()
        print(seed, flush=True)
        with np.load(a.margin / f"pred{seed}.npz") as f:
            b = dict(zip(keys, f["submitted_recipe"], strict=True))
            margin = dict(zip(keys, f["sentence"], strict=True))
        raw = None
        if a.first:
            with np.load(a.first / f"pred{seed}.npz") as f:
                assert np.array_equal(f["submitted_recipe"], list(b.values()))
                raw = {
                    n: dict(zip(keys, f["raw_" + n], strict=True))
                    for n in ("late", "joint", "joint_source")
                }
        bias = prior(rows, p, seed, a.strict)
        runs = variants(p, b, margin, bias, raw)
        elapsed = time.perf_counter() - t
        log = {"fit_sec": elapsed, "diagnostic": diagnostic(p, b), "runs": {}}
        runs["submitted_recipe"] = b
        for name, m in runs.items():
            start = time.perf_counter()
            z = measure(p, m, detail=True)
            dt = time.perf_counter() - start
            report(name, z, dt)
            log["runs"][name] = {"metrics": z, "screen_sec": dt}
        (a.out / f"metrics{seed}.json").write_text(json.dumps(log, indent=2))
        np.savez_compressed(
            a.out / f"pred{seed}.npz",
            **{n: [m[k] for k in keys] for n, m in runs.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["project", "margin", "out"]:
        p.add_argument(n, type=Path)
    p.add_argument("--first", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[2027, 73])
    p.add_argument("--strict", action="store_true")
    run(p.parse_args())
