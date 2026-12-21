"""Exploratory decoder controls. Reuse existing rules without refitting any model."""

import json
import sys
from pathlib import Path

import numpy as np

from grader import read
from phase1.data import kit
from screen import cluster
from transfer_model import GAP, quant
from transfer_score import measure, panels


def merge(p, raw, gaps):
    result = {}
    for (lang, metric), (groups, *_) in p.items():
        values = np.array([[raw[k] for k in g] for g in groups])
        gap = gaps[lang][metric] if gaps else 0.25
        z = quant(cluster(values, gap))
        result.update(zip([k for g in groups for k in g], z.ravel(), strict=True))
    return result


def run(root, out):
    p = panels(
        read(root / "system.jsonl"),
        read(root / "ratings.jsonl"),
        root / "official_scorer.py",
    )
    keys = [k for g, *_ in p.values() for b in g for k in b]
    result = {}
    d = out / "decoder"
    d.mkdir(exist_ok=True)
    for seed in (2027, 73):
        with np.load(out / f"pred{seed}.npz") as a:
            v = {
                n: dict(zip(keys, a[n], strict=True))
                for n in ("submitted_recipe", "primary", "continuous")
            }
        v["legacy_gap"] = merge(p, v["continuous"], GAP)
        v["quarter"] = merge(p, v["continuous"], None)
        result[seed] = {k: measure(p, s, detail=True) for k, s in v.items()}
        for n, z in result[seed].items():
            print(seed, n, *(np.round(z[l], 6) for l in ["en", "zh"]), flush=True)
        np.savez(
            d / f"pred{seed}.npz", **{n: [s[k] for k in keys] for n, s in v.items()}
        )
    (out / "decisions.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(kit(sys.argv[1]), Path(sys.argv[2]))
