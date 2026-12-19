"""Build leakage-controlled inner cross-validation predictions for each outer training set."""

import argparse
from pathlib import Path

import numpy as np

from experiment import grouped
from grader import read, render, write
from panel import fit_panel

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = read("private/system.jsonl")
    truth = read("private/ratings.jsonl")
    for i, (train, held) in enumerate(
        grouped({r["encounter_id"]: r["encounter_id"] for r in rows}, 5, args.seed)
    ):
        a = [r for r in rows if r["encounter_id"] in train]
        b = [r for r in truth if r["encounter_id"] in train]
        models = fit_panel(a, b, 791 + i, args.encoder, nfolds=3)
        folder = args.out / str(i)
        folder.mkdir(parents=True, exist_ok=False)
        for n, v in models.items():
            scores = {
                k: float(np.clip(0.5 + 0.2 * x if n.endswith("rel") else x, 0, 1))
                for k, x in v.items()
            }
            write(folder / (n + ".jsonl"), render(a, scores))
        print(i, flush=True)
