"""Recreate the submitted model with connected answer templates kept together."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from augment import aggregate, correct
from grader import index, read, render, write
from offset import shrink
from panel import fit_panel
from stack import inputs
from transfer_folds import families, splits


def format_panel(models):
    return {
        n: {
            k: float(np.clip(0.5 + 0.2 * x if n.endswith("rel") else x, 0, 1))
            for k, x in v.items()
        }
        for n, v in models.items()
    }


def run(a):
    t = perf_counter()
    rows = read(a.source / "system.jsonl")
    ratings = read(a.source / "ratings.jsonl")
    group = families(rows)
    print("families", len(set(group.values())))
    ev = aggregate(rows, a.source / "nli.jsonl")
    for seed in a.seeds:
        t = perf_counter()
        full = format_panel(fit_panel(rows, ratings, seed, a.encoder, families=group))
        x = inputs(full)
        print("outer panel", seed, round(perf_counter() - t, 2), flush=True)
        result = {}
        for i, (tr, te) in enumerate(splits(rows, seed, True)):
            sub = [r for r in rows if r["encounter_id"] in tr]
            y = [r for r in ratings if r["encounter_id"] in tr]
            inner = format_panel(
                fit_panel(sub, y, 791 + i, a.encoder, nfolds=3, families=group)
            )
            held = {k: v for k, v in x.items() if k[0] in te}
            out = correct(inputs(inner), held, full, index(y, True), ev)
            result.update(
                {k: out["fixed" if k[1] == "en" else "half"][k] for k in held}
            )
            print("inner", i, round(perf_counter() - t, 2), flush=True)
        write(
            a.out / f"strict{seed}.jsonl",
            shrink(render(rows, result), {"en": 0.5, "zh": 0.75}),
        )
        print("baseline seconds", seed, round(perf_counter() - t, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("encoder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[2027, 73])
    run(p.parse_args())
