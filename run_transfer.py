"""Run the frozen comparisons on local development data. No network or submission."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from grader import SCORER, digest, read
from transfer_model import ARMS, decode, features, predict
from transfer_score import measure, panels, unpack


def report(name, metrics, dt):
    print(
        name, *[np.round(metrics[l], 5) for l in ["en", "zh"]], round(dt, 2), flush=True
    )


def run(a):
    if digest(a.project / "official_scorer.py") != SCORER:
        raise ValueError("scorer changed")
    source = a.project / "private"
    rows = read(source / "system.jsonl")
    p = panels(rows, read(source / "ratings.jsonl"), a.project / "official_scorer.py")
    keys = [k for g, *_ in p.values() for block in g for k in block]
    feat = features(rows, a.cache / "matrix.jsonl")
    a.out.mkdir(exist_ok=False, parents=True)
    arms = ARMS
    if a.ablate:
        arms = {
            f"without_{name}": tuple(n for n in ARMS["multi"] if n != name)
            for name in ("nli", "token", "lex", "sent")
        }
        arms["no_fine_matching"] = tuple(
            n for n in ARMS["multi"] if n not in ("nli", "token")
        )
    for seed in a.seeds:
        start = time.perf_counter()
        base_path = (
            a.cache / f"strict{seed}.jsonl"
            if a.strict
            else a.project / f"runs/aug{seed}/bilingual/prediction.jsonl"
        )
        base = unpack(read(base_path), keys)
        runs = {"submitted_recipe": base}
        log = {"seed": seed, "strict": a.strict}
        t = time.perf_counter()
        log["solver_sec"] = {}
        raw = predict(rows, p, feat, seed, a.strict, arms=arms, times=log["solver_sec"])
        log["all_fit_sec"] = time.perf_counter() - t
        print("seed", seed, "fit seconds", log["all_fit_sec"], flush=True)
        for name, m in raw.items():
            runs[name] = decode(p, m)
        stats = {}
        for name, vals in runs.items():
            t = time.perf_counter()
            metrics = measure(p, vals, detail=True)
            elapsed = time.perf_counter() - t
            report(name, metrics, elapsed)
            stats[name] = {"metrics": metrics, "screen_sec": elapsed}
        log["runs"] = stats
        np.savez_compressed(
            a.out / f"pred{seed}.npz",
            **{n: np.array([m[k] for k in keys]) for n, m in runs.items()},
            **{"raw_" + n: np.array([m[k] for k in keys]) for n, m in raw.items()},
        )
        log["total_sec"] = time.perf_counter() - start
        (a.out / f"metrics{seed}.json").write_text(
            json.dumps(log, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["project", "cache", "out"]:
        p.add_argument(n, type=Path)
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[2027, 73])
    run(p.parse_args())
