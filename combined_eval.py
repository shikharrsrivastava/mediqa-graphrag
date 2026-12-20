"""Locked exploratory fusion on the original or repeated-template folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from grader import index, read
from margin_eval import calculate, make_design, margin_features, predict
from refine_scores import prior
from run_transfer import report
from specificity import neighbors
from transfer_folds import splits
from transfer_model import quant
from transfer_score import measure, panels, unpack


def combine(p, base, sentence, bias):
    return {
        k: sentence[k] if k[1] == "en" else quant(s + 0.35 * bias[k[0], k[1], k[4]])
        for k, s in base.items()
    }


def run(a):
    src = a.project / "private"
    rows = read(src / "system.jsonl")
    p = panels(rows, read(src / "ratings.jsonl"), a.project / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    bank = neighbors(dict.fromkeys(k[:4] for k in index(rows)), a.cache)
    methods = ["sentence"]
    sims = calculate(bank, methods)
    a.out.mkdir(exist_ok=True, parents=True)
    for seed in a.seeds:
        print("seed", seed, flush=True)
        f = (
            a.cache / f"strict{seed}.jsonl"
            if a.strict
            else a.project / f"runs/aug{seed}/bilingual/prediction.jsonl"
        )
        base = unpack(read(f), keys)
        t = perf_counter()
        v = {}
        for tr, te in splits(rows, seed, a.strict):
            feat = margin_features(bank, sims, tr)
            v.update(predict(p, make_design(feat, methods), base, tr))
        delta = prior(rows, p, seed, a.strict)
        candidate = combine(p, base, {k: s[0] for k, s in v.items()}, delta)
        dt = perf_counter() - t
        runs = {"submitted_recipe": base, "combined": candidate}
        log = {"fit_sec": dt, "runs": {}}
        for name, m in runs.items():
            start = perf_counter()
            z = measure(p, m, detail=True)
            t = perf_counter() - start
            report(name, z, t)
            log["runs"][name] = {"metrics": z, "screen_sec": t}
        (a.out / f"metrics{seed}.json").write_text(json.dumps(log, indent=2))
        np.savez_compressed(
            a.out / f"pred{seed}.npz",
            **{n: [m[k] for k in keys] for n, m in runs.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["project", "cache", "out"]:
        p.add_argument(n, type=Path)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[2027, 73])
    run(p.parse_args())
