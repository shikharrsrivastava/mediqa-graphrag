"""Do the independent retrieval diagnostics add useful information to a frozen grader?"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from grader import index, read
from run_transfer import report
from specificity import neighbors
from transfer_folds import splits
from transfer_model import quant
from transfer_score import measure, panels, unpack


def calculate(bank, methods):
    """Pre-sort similarities once. Each training fold gets its own distractor pool."""
    output = {}
    for l, (keys, owners, sims) in bank.items():
        output[l] = {}
        for name in methods:
            s = {
                "char": sims[0],
                "mean": sims[1],
                "sentence": sims[2],
                "hybrid": sims[2] + 0.5 * sims[0],
            }[name]
            mask = np.array([owners == k[0] for k in keys])
            same = s[mask].reshape(len(keys), -1)
            output[l][name] = (s, same, mask)
    return output


def margin_features(bank, sim, tr):
    out = {}
    for l, (keys, owners, _) in bank.items():
        mask = np.isin(owners, sorted(tr))
        for n, (s, same, own) in sim[l].items():
            allowed = mask[None, :] & ~own
            hard = np.partition(np.where(allowed, s, -np.inf), -10, axis=1)[:, -10:]
            if not np.isfinite(hard).all():
                raise ValueError("too few unrelated training sources")
            avg = (s * allowed).sum(1) / allowed.sum(1)
            a = same.mean(1)
            f = np.c_[
                a,
                same.std(1),
                same.max(1),
                a - avg,
                a - hard.mean(1),
                same.max(1) - hard.max(1),
            ]
            for k, x in zip(keys, f):
                out.setdefault(k, {})[n] = x
    return out


def make_design(feat, methods):
    keys = list(feat)
    match = {(e, l, a): k for k in keys for e, l, _, a in [k]}
    x = {}
    for k in keys:
        alt = match.get((k[0], "en" if k[1] == "zh" else "zh", k[3]), k)
        x[k] = np.array([np.r_[feat[k][m], feat[alt][m]] for m in methods])
    return x


def predict(p, x, base, tr):
    out = {}
    for blocks, y, *_ in p.values():
        a = np.array([g[0][0] in tr for g in blocks])
        q = np.array([[x[k[:4]] for k in g] for g in blocks])
        # Each method gets its own training-only scale.
        z = (q - q[a].mean((0, 1))) / np.maximum(q[a].std((0, 1)), 1.0e-6)
        z = z.clip(-3, 3)
        z = np.concatenate([z, z - z.mean(axis=1, keepdims=True)], axis=3)
        t = z[a].reshape(-1, *z.shape[2:]).transpose(1, 0, 2)
        targets = y[a].mean(2).ravel()
        # Shrink high variance coefficients. We only move existing tie clusters.
        lin = np.linalg.solve(
            t.transpose(0, 2, 1) @ t + len(targets) * 0.4 * np.eye(t.shape[-1]),
            (t.transpose(0, 2, 1) @ (targets - targets.mean()))[..., None],
        )[..., 0]
        pred = np.einsum("bgmd,md->bgm", z[~a], lin)
        old = np.array([[base[k] for k in g] for g, fit in zip(blocks, a) if not fit])
        eq = old[:, :, None] == old[:, None, :]
        delta = eq @ pred / eq.sum(2, keepdims=True)
        # Blend on the same scale as offset.shrink. Preserve every existing tie.
        s = quant(old[:, :, None] + 0.13 * delta)
        for g, v in zip([g for g, fit in zip(blocks, a) if not fit], s):
            out.update(zip(g, v))
    return out


def run(a):
    src = a.project / "private"
    rows = read(src / "system.jsonl")
    p = panels(rows, read(src / "ratings.jsonl"), a.project / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    bank = neighbors(dict.fromkeys(k[:4] for k in index(rows)), a.cache)
    methods = ["char", "mean", "sentence", "hybrid"]
    sims = calculate(bank, methods)
    if a.controls:
        methods = ["sentence", "supplied", "average_negative", "supplied_mono"]
        sims = calculate(bank, ["sentence"])
    a.out.mkdir(exist_ok=False, parents=True)
    for seed in a.seeds:
        print("seed", seed, flush=True)
        f = (
            a.cache / f"strict{seed}.jsonl"
            if a.strict
            else a.project / f"runs/aug{seed}/bilingual/prediction.jsonl"
        )
        base = unpack(read(f), keys)
        t = time.perf_counter()
        v = {}
        for tr, te in splits(rows, seed, a.strict):
            feat = margin_features(bank, sims, tr)
            if a.controls:
                for entry in feat.values():
                    entry["supplied"] = entry["sentence"][:3]
                    entry["supplied_mono"] = entry["sentence"][:3]
                    entry["average_negative"] = entry["sentence"][:4]
                # Preserve the original penalty per coefficient and pad unused inputs with zeros.
                for entry in feat.values():
                    for name, v0 in entry.items():
                        entry[name] = np.pad(v0, (0, 6 - len(v0)))
            x = make_design(feat, methods)
            if a.controls:
                for item in x.values():
                    item[3, 6:] = 0
            v.update(predict(p, x, base, tr))
        elapsed = time.perf_counter() - t
        print("fit seconds", elapsed, flush=True)
        runs = {
            "submitted_recipe": base,
            **{n: {k: u[j] for k, u in v.items()} for j, n in enumerate(methods)},
        }
        log = {"fit_sec": elapsed, "runs": {}}
        for n, m in runs.items():
            start = time.perf_counter()
            z = measure(p, m, detail=True)
            dt = time.perf_counter() - start
            report(n, z, dt)
            log["runs"][n] = {"metrics": z, "screen_sec": dt}
        (a.out / f"metrics{seed}.json").write_text(json.dumps(log, indent=2))
        np.savez_compressed(
            a.out / f"pred{seed}.npz",
            **{n: [m[k] for k in keys] for n, m in runs.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["project", "cache", "out"]:
        p.add_argument(n, type=Path)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[2027, 73])
    run(p.parse_args())
