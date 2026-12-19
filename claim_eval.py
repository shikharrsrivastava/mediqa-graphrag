"""Replay only the frozen claim recipe. Reject cache mismatches and incomplete splits."""

import argparse
from pathlib import Path

from augment import correct
from claims import load
from experiment import evaluate
from grader import SCORER, digest, folds, index, read, render, write
from offset import shrink
from screen import loadmodels
from stack import inputs


def one_fold(train, held, models, truth, ev):
    if set(train) & set(held):
        raise ValueError("Overlap")
    train_ids = {k[0] for k in train}
    if train_ids & {k[0] for k in held}:
        raise ValueError("Case overlap")
    subset = {k: v for k, v in truth.items() if k[0] in train_ids}
    if {k[:-1] for k in subset} != set(train):
        raise ValueError("Missing training predictions")
    res = correct(train, held, models, subset, ev)
    return {k: res["fixed" if k[1] == "en" else "half"][k] for k in held}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[2027, 73], default=2027)
    p.add_argument("--inner", type=Path, required=True)
    p.add_argument("--cache",default="private/claims.jsonl")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Unexpected scorer")
    rows = read("private/system.jsonl")
    truth = index(read("private/ratings.jsonl"), True)
    if index(rows).keys() != truth.keys():
        raise ValueError("Template mismatch")
    ev = load(rows, a.cache)
    models = loadmodels("runs/panel" + str(a.seed))
    full = inputs(models)
    pred = {}
    for i, (tr, te) in enumerate(folds(full, 5, a.seed)):
        train = inputs(loadmodels(a.inner / str(i)))
        if {k[0] for k in train} != tr:
            raise ValueError("Invalid inner split")
        held = {k: v for k, v in full.items() if k[0] in te}
        if pred.keys() & held.keys():
            raise ValueError("Repeated held-out row")
        pred.update(one_fold(train, held, models, truth, ev))
    if set(pred) != set(full):
        raise ValueError("Incomplete predictions")
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "prediction.jsonl", shrink(render(rows, pred), dict(en=0.5, zh=0.75)))
    evaluate("official_scorer.py", "private/ratings.jsonl", a.out)
