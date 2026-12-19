"""Apply the development recipe to predictions for one complete split."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import SCORER, digest, index, read, render, write
from screen import cluster, loadmodels

RECIPE = {
    "en": dict(
        disagree=("dense", 0.30),
        completeness=("mix", 0.15),
        factualaccuracy=("retrieve", 0.15),
        overall=("mix", 0.10),
    ),
    "zh": dict(
        disagree=("dense", 0.30),
        completeness=("mix", 0.15),
        factualaccuracy=("mix", 0.25),
        overall=("mix", 0.20),
        relevance=("lex", 0.20),
    ),
}


def combine(rows, models, control=None):
    blocks = defaultdict(dict)
    for key in index(rows):
        blocks[key[0], key[1], key[4]][key[:-1]] = None
    out = {}
    for (_, lang, m), block in blocks.items():
        name, gap = RECIPE[lang][m]
        if control == "no_graph":
            if name == "mix":
                name = "flat_mix"
        elif control:
            name = control
        sources = (
            ["lex", "graph"]
            if name == "mix"
            else (["lex", "retrieve"] if name == "flat_mix" else [name])
        )
        values = np.array(
            [
                [
                    np.mean([models[s + reg][k] for s in sources for reg in ("1", "5")])
                    for k in block
                ]
            ]
        )
        out.update(zip(block, cluster(values, gap)[0]))
    return render(rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("output", type=Path)
    p.add_argument("--template", default="private/system.jsonl")
    p.add_argument("--gold")
    p.add_argument(
        "--control", choices=["no_graph", "lex", "dense", "retrieve", "graph", "mix"]
    )
    a = p.parse_args()
    rows = read(a.template)
    pred = combine(rows, loadmodels(a.folder), a.control)
    a.output.mkdir(parents=True, exist_ok=False)
    write(a.output / "prediction.jsonl", pred)
    if a.gold:
        from experiment import evaluate

        if digest("official_scorer.py") != SCORER:
            raise ValueError("Scorer changed")
        evaluate("official_scorer.py", a.gold, a.output)
