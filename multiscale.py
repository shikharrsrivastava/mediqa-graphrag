"""Exploratory joint use of full-answer NLI, graph NLI and bidirectional sentence coverage."""

import argparse
from pathlib import Path

import numpy as np

from augment import aggregate
from claims import load
from experiment import evaluate
from focused_eval import pool
from grader import SCORER, digest, folds, index, read, render, write
from offset import shrink
from screen import loadmodels
from stack import inputs


def combine(rows, root):
    blocks = [
        load(rows, root / "focus.jsonl"),
        load(rows, root / "claims.jsonl"),
        aggregate(rows, root / "nli.jsonl"),
    ]
    return {k: np.concatenate([d[k] for d in blocks]) for k in blocks[0]}


def main(a):
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Unexpected scorer")
    rows = read("private/system.jsonl")
    gold = index(read("private/ratings.jsonl"), True)
    if index(rows).keys() != gold.keys():
        raise ValueError("Missing rows")
    ev = combine(rows, a.cache)
    models = loadmodels("runs/panel" + str(a.seed))
    full = inputs(models)
    pred = {}
    for i, (tr, te) in enumerate(folds(full, 5, a.seed)):
        train = inputs(loadmodels(a.inner / str(i)))
        if {k[0] for k in train} != tr:
            raise ValueError("Inner cache mismatch")
        held = {k: v for k, v in full.items() if k[0] in te}
        if held.keys() & pred.keys():
            raise ValueError("Encounter reused")
        pred.update(pool(train, held, models, gold, ev))
    if pred.keys() != full.keys():
        raise ValueError("Missing predictions")
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "prediction.jsonl", shrink(render(rows, pred), dict(en=0.5, zh=0.75)))
    evaluate("official_scorer.py", "private/ratings.jsonl", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[2027, 73], required=True)
    p.add_argument("--inner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("private"))
    main(p.parse_args())
