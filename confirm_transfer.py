"""Verify selected development predictions with the original scoring program."""

import argparse
import json
import runpy
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from grader import SCORER, digest, read, render, write
from transfer_ci import intervals
from transfer_score import measure, panels


def verify(a):
    scorer = a.project / "official_scorer.py"
    if digest(scorer) != SCORER:
        raise ValueError("scorer changed")
    gold = a.project / "private/ratings.jsonl"
    rows = read(a.project / "private/system.jsonl")
    p = panels(rows, read(gold), scorer)
    keys = [k for g, *_ in p.values() for b in g for k in b]
    a.out.mkdir(exist_ok=False, parents=True)
    for seed in a.seeds:
        with np.load(a.directory / f"{a.prefix}{seed}.npz") as saved:
            vals = {
                n: dict(zip(keys, saved[n], strict=True)) for n in [a.base, *a.methods]
            }
        checked = {}
        for n, s in vals.items():
            start = time.perf_counter()
            path = a.out / f"{n}-{seed}"
            path.mkdir()
            if n == a.base and a.reuse:
                from transfer_score import unpack

                before = a.project / f"runs/aug{seed}/bilingual"
                if unpack(read(before / "prediction.jsonl"), keys) != s:
                    raise ValueError("not the original baseline")
                results = json.loads((before / "scores.json").read_text())
                dt = 0.0
            else:
                spec = path / "prediction.jsonl"
                write(spec, render(rows, s))
                sys.argv = [
                    str(scorer),
                    str(gold),
                    str(spec),
                    str(path / "scores.json"),
                ]
                with (path / "log.txt").open("w") as f, redirect_stdout(f):
                    runpy.run_path(str(scorer), run_name="__main__")
                dt = time.perf_counter() - start
                results = json.loads((path / "scores.json").read_text())
                spec.unlink()
            checked[n] = {"seconds": dt}
            fast = measure(p, s)
            for l in ["en", "zh"]:
                z = [
                    results[f"ALL-{l}-ALL-{k}"]
                    for k in [
                        "False-mean",
                        "pairwise_accuracy",
                        "relativegroupadv-mean",
                        "3scoring-mean",
                    ]
                ]
                print(
                    n,
                    seed,
                    l,
                    np.round(z, 6),
                    "seconds",
                    round(dt, 2),
                    "screen error",
                    np.max(np.abs(np.asarray(fast[l]) - z)),
                    flush=True,
                )
                checked[n][l] = z
            (a.out / f"official{seed}.json").write_text(json.dumps(checked, indent=2))
        if a.draws and seed == 2027:
            ci = intervals(p, vals, a.base, a.methods, a.draws)
            for n, d in ci.items():
                for l, b in d.items():
                    assert abs(checked[n][l][-1] - b["challenger"]) < 1e-8
                    assert abs(checked[a.base][l][-1] - b["baseline"]) < 1e-8
            (a.out / "ci.json").write_text(json.dumps(ci, indent=2))
            print(ci, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["project", "directory", "out"]:
        p.add_argument(n, type=Path)
    p.add_argument("methods", nargs="+")
    p.add_argument("--base", default="submitted_recipe")
    p.add_argument("--prefix", default="pred")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--draws", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[2027, 73])
    verify(p.parse_args())
