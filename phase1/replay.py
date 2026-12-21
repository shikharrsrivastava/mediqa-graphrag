"""CPU rehearsal of private fold persistence, decoding and full official scoring."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from grader import read
from phase1.checkpoint import configure, fold_file
from phase1.data import LOCK, examples, kit, manifest
from phase1.run import decode_folds, official
from transfer_score import panels


def replay(root, folder):
    rows = read(root / "system.jsonl")
    gold = read(root / "ratings.jsonl")
    groups, _ = examples(rows, gold)
    _, folds = manifest(rows)
    p = panels(rows, gold, root / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    with np.load(folder / "pred2027.npz") as archive:
        raw = dict(zip(keys, np.load(folder / "raw2027.npy"), strict=True))
        expected = archive["primary"]
    config = {"mode": "rehearsal", "split": LOCK}
    with TemporaryDirectory(dir=folder) as work:
        path = Path(work)

        def save(i, token):
            held = [g for g in groups if g.encounter in folds[i][1]]
            fold_file(path, i, token, held, {k: raw[k] for g in held for k in g.keys})

        save(0, configure(path, config, False))
        run_id = configure(path, config, True)
        seen = {}
        for i, (_, te) in enumerate(folds):
            held = [g for g in groups if g.encounter in te]
            cached = fold_file(path, i, run_id, held)
            if cached is None:
                if not i:
                    raise ValueError("missing pilot")
                save(i, run_id)
                cached = fold_file(path, i, run_id, held)
            if seen.keys() & cached.keys():
                raise ValueError("duplicate fold")
            seen.update(cached)
        if seen != raw:
            raise ValueError("round trip mismatch")
        decoded = decode_folds(groups, seen)
        np.testing.assert_allclose(
            [decoded[k] for k in keys], expected, atol=0, rtol=0
        )
        scores = official(root, path, rows, gold, decoded)
        checks = json.loads((folder / "results.json").read_text())["2027"]["scores"][
            "primary"
        ]
        for lang, val in scores.items():
            np.testing.assert_allclose(val, checks[lang][-1], atol=1e-7, rtol=0)
        print("replayed frozen probe", len(rows), "rows", len(seen), "grades", scores)


if __name__ == "__main__":
    replay(kit(sys.argv[1]), Path(sys.argv[2]))
