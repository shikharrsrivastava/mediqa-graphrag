"""Combine evidence across the metrics for the same answer without new labels."""

import argparse
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import read
from run_transfer import report
from transfer_model import quant
from transfer_score import measure, panels, unpack


def consensus(values):
    # One shared latent direction: higher is better except disagreement.
    # First center within each candidate panel to remove scale differences.
    groups = defaultdict(list)
    for k in values:
        groups[k[0], k[1], k[4]].append(k)
    out = defaultdict(list)
    for (e, l, m), block in groups.items():
        s = np.array([values[k] for k in block])
        # Do not amplify tiny differences.
        v = (s - s.mean()) / (0.07 + s.std()) * (-1 if m == "disagree" else 1)
        for k, x in zip(block, v):
            out[e, l, k[3]].append(x)
    return {k: np.mean(v) for k, v in out.items()}


def fuse(p, base, other=None, both=True, keep=False):
    q = consensus(other if other is not None else base)
    out = {}
    for (l, m), (groups, *_) in p.items():
        sibling = "zh" if l == "en" else "en"
        for g in groups:
            s = np.array([base[k] for k in g])
            extra = np.array([q[k[0], l, k[3]] for k in g])
            if both:
                x = np.array([q.get((k[0], sibling, k[3]), 0.0) for k in g])
                extra = 0.6 * extra + 0.4 * x
            d = 0.055 * (extra - extra.mean()) * (-1 if m == "disagree" else 1)
            # Preserve or re-evaluate existing ties using shared evidence.
            order = np.argsort(s + d)
            u = s + d
            if keep:
                for v in np.unique(s):
                    u[s == v] = s[s == v] + d[s == v].mean()
            else:
                groups2 = [[i] for i in order]
                gap = 0.037 if m in ["disagree", "relevance"] else 0.022
                while len(groups2) > 1:
                    dist, j = min(
                        (u[b[-1]] - u[a[0]], j)
                        for j, (a, b) in enumerate(itertools.pairwise(groups2))
                    )
                    if dist > gap:
                        break
                    groups2[j] += groups2.pop(j + 1)
                for b in groups2:
                    u[b] = u[b].mean()
            out.update(zip(g, quant(u)))
    return out


def run(a):
    src = a.project / "private"
    rows = read(src / "system.jsonl")
    p = panels(rows, read(src / "ratings.jsonl"), a.project / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    for seed in [2027, 73]:
        b = unpack(read(a.project / f"runs/aug{seed}/bilingual/prediction.jsonl"), keys)
        print(seed, flush=True)
        out = {"base": b}
        log = {}

        def test(name, func, out=out, log=log):
            t = time.perf_counter()
            out[name] = func()
            dt = time.perf_counter() - t
            z = measure(p, out[name], detail=True)
            report(name, z, dt)
            log[name] = {"metrics": z, "seconds": dt}

        test("base", lambda b=b: b)
        if not a.inp:
            test("local", lambda b=b: fuse(p, b, both=False))
            test("bilingual", lambda b=b: fuse(p, b))
            test("grouped", lambda b=b: fuse(p, b, keep=True))
        else:
            with np.load(a.inp / f"pred{seed}.npz") as preds:
                for name in ["sparse", "dense", "late", "joint", "joint_source"]:
                    q = dict(zip(keys, preds["raw_" + name]))
                    test(name, lambda b=b, q=q: fuse(p, b, q))
        np.savez_compressed(
            a.out / f"fusion{seed}.npz",
            **{n: np.array([v[k] for k in keys]) for n, v in out.items()},
        )
        (a.out / f"fusion{seed}.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--inp", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    run(a)
