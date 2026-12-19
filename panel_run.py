import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import SCORER, digest, index, read, render, write
from scoring import options
from screen import cluster, loadmodels


def combine(rows, models, recipe):
    blocks = defaultdict(lambda: defaultdict(dict))
    for k in index(rows):
        blocks[k[1], k[4]][k[0]][k[:-1]] = None
    out = {}
    for (lang, m), cases in blocks.items():
        name, gap = recipe[lang][m]
        # Handle varying candidate counts at inference
        by_size = defaultdict(list)
        for b in cases.values():
            by_size[len(b)].append(list(b))
        for keys in by_size.values():
            mat = {
                n: np.array([[v[k] for k in b] for b in keys])
                for n, v in models.items()
            }
            s = dict(options(mat))[name]
            result = cluster(s, gap)
            if not np.isfinite(result).all():
                raise ValueError("Invalid scores")
            for b, values in zip(keys, result):
                out.update(zip(b, np.clip(values, 0, 1)))
    return render(rows, out)


RECIPE = {
    "en": dict(
        disagree=("both", 0.35),
        completeness=("richrank", 0.1),
        factualaccuracy=("ensemblemix", 0.1),
        overall=("ensemblerank", 0.1),
    ),
    "zh": dict(
        disagree=("base", 0.25),
        completeness=("rich", 0.15),
        factualaccuracy=("base", 0.25),
        overall=("ensemblemix", 0.2),
        relevance=("bothmix", 0.25),
    ),
}
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("out", type=Path)
    p.add_argument("--template", default="private/system.jsonl")
    p.add_argument("--gold")
    p.add_argument("--shared", action="store_true", help="Shared ensemble control")
    a = p.parse_args()
    recipe = RECIPE
    if a.shared:
        recipe = {
            lang: {
                m: (
                    "ensemblemix",
                    0.25
                    if m in ("disagree", "relevance")
                    else (0.1 if lang == "en" else 0.175),
                )
                for m in metrics
            }
            for lang, metrics in RECIPE.items()
        }
    values = combine(read(a.template), loadmodels(a.folder), recipe)
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "prediction.jsonl", values)
    if a.gold:
        from experiment import evaluate

        if digest("official_scorer.py") != SCORER:
            raise ValueError("Scorer changed")
        evaluate("official_scorer.py", a.gold, a.out)
