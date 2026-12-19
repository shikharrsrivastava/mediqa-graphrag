"""Use identical folds and panel predictions across retrieval variants."""

import argparse
from collections import defaultdict
from pathlib import Path

from claim_eval import one_fold
from claims import load
from experiment import evaluate
from grader import SCORER, digest, folds, index, read, render, write
from graph_retrieval import ARMS
from offset import shrink
from screen import loadmodels
from stack import inputs


def evaluate_graph(seed, inner, folder, out):
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Unexpected scorer")
    rows = read("private/system.jsonl")
    gold = index(read("private/ratings.jsonl"), True)
    if index(rows).keys() != gold.keys():
        raise ValueError("Unmatched ratings")
    features = {m: load(rows, folder / (m + ".jsonl")) for m in ARMS}
    models = loadmodels("runs/panel" + str(seed))
    full = inputs(models)
    values = defaultdict(dict)
    for i, (tr, te) in enumerate(folds(full, 5, seed)):
        train = inputs(loadmodels(inner / str(i)))
        if {k[0] for k in train} != tr:
            raise ValueError("Cache mismatch")
        held = {k: v for k, v in full.items() if k[0] in te}
        for arm in ARMS:
            if held.keys() & values[arm].keys():
                raise ValueError("Repeated case")
            values[arm].update(one_fold(train, held, models, gold, features[arm]))
    for arm in ARMS:
        if values[arm].keys() != full.keys():
            raise ValueError("Incomplete output")
        folder = out / arm
        folder.mkdir(exist_ok=False, parents=True)
        write(
            folder / "prediction.jsonl",
            shrink(render(rows, values[arm]), dict(en=0.5, zh=0.75)),
        )
        evaluate("official_scorer.py", "private/ratings.jsonl", folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[2027, 73], default=2027)
    p.add_argument("--inner", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("private/graph"))
    a = p.parse_args()
    evaluate_graph(a.seed, a.inner, a.cache, Path("runs/graph" + str(a.seed)))
