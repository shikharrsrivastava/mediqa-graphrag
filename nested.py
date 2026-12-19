"""Select per-axis model and tie threshold only on inner training folds."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment import evaluate, grouped
from grader import SCORER, axes, digest, index, read, write
from panel import fit_panel
from panel_run import combine
from scoring import scores
from screen import loadmodels


def inner(rows, gold, seed, encoder):
    models = fit_panel(rows, gold, seed, encoder, nfolds=3)
    for n, v in models.items():
        models[n] = {
            k: float(np.clip(0.5 + 0.2 * x if n.endswith("rel") else x, 0, 1))
            for k, x in v.items()
        }
    recipe = {}
    truth = index(gold, True)
    for lang in ("en", "zh"):
        recipe[lang] = {}
        for m in axes(lang):
            _, name, gap = max(scores(truth, lang, m, models))
            recipe[lang][m] = (name, gap)
    return recipe


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="Outer predictions produced by panel.py, seed 2027")
    p.add_argument("--encoder", default="models/e5")
    a = p.parse_args()
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Scorer changed")
    rows = read("private/system.jsonl")
    gold = read("private/ratings.jsonl")
    models = loadmodels(a.folder)
    out = Path(a.folder) / "nested"
    out.mkdir(exist_ok=False)
    store = {}
    for i, (train, held) in enumerate(
        grouped({r["encounter_id"]: r["encounter_id"] for r in rows}, 5, 2027)
    ):
        fitrows = [r for r in rows if r["encounter_id"] in train]
        fitgold = [r for r in gold if r["encounter_id"] in train]
        selected = inner(fitrows, fitgold, 791 + i, a.encoder)
        (out / f"fold{i}.json").write_text(json.dumps(selected, indent=2))
        valid = [r for r in rows if r["encounter_id"] in held]
        store.update(index(combine(valid, models, selected)))
        print(i + 1, len(store), flush=True)
    write(out / "prediction.jsonl", [store[k] for k in index(rows)])
    evaluate("official_scorer.py", "private/ratings.jsonl", out)
