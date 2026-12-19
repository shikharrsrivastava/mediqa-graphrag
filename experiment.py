"""Train a shared judge, run grouped cross-validation and score using the public evaluator."""

import argparse
import importlib.metadata as meta
import json
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from features import REVISION, extract
from grader import SCORER, digest, folds, index, predict, read, render, subset, write
from joint import fit, infer


def families(data, mapping):
    ids = {k[0] for k in data}
    if mapping is None:
        return {i: i for i in ids}
    lut = json.loads(Path(mapping).read_text())
    if not all(isinstance(lut.get(str(i)), str) and lut[str(i)].strip() for i in ids):
        raise ValueError("Expected one nonempty case-family string per encounter ID")
    return {i: lut[str(i)] for i in ids}


def grouped(lookup, n, seed):
    for a, b in folds([(i,) for i in set(lookup.values())], n, seed):
        train = {e for e, v in lookup.items() if v in a}
        valid = {e for e, v in lookup.items() if v in b}
        yield train, valid


def evaluate(scorer, gold, path):
    with (path / "scorer.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                scorer,
                gold,
                str(path / "prediction.jsonl"),
                str(path / "scores.json"),
            ],
            stdout=log,
            check=True,
        )
    scores = json.loads((path / "scores.json").read_text())
    report = {}
    for lang in ("en", "zh"):
        s = {
            label: scores[f"ALL-{lang}-ALL-{column}"]
            for label, column in [
                ("direct", "False-mean"),
                ("pair", "pairwise_accuracy"),
                ("relative", "relativegroupadv-mean"),
                ("composite", "3scoring-mean"),
            ]
        }
        if not all(np.isfinite(v) and -1 <= v <= 1 for v in s.values()):
            raise ValueError(
                f"Undefined {lang} scores in {path.name}. Check for constant axes."
            )
        report[lang] = s
        print(
            f"{path.name:10} {lang}",
            *(f"{k}={v:.5f}" for k, v in s.items()),
            flush=True,
        )
    return report


def run(a):
    torch.set_num_threads(1)
    if a.epochs < 1 or a.margin < 0 or a.penalty < 0:
        raise ValueError("Invalid model parameters")
    if not a.test and digest(a.scorer) != SCORER:
        raise ValueError("Review official scorer changes")
    dev = read(a.dev)
    gold = index(read(a.gold), True)
    if gold.keys() != index(dev).keys():
        raise ValueError("System template and gold keys differ")
    labels = defaultdict(dict)
    for k, r in gold.items():
        labels[k[:-1]][k[-1]] = float(r["value"])
    if a.test and bool(a.judge) != bool(a.test_judge):
        raise ValueError("Use consistent judge features in development and test")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = {
        "args": vars(a),
        "python": platform.python_version(),
        "versions": {
            p: meta.version(p)
            for p in (
                "torch",
                "numpy",
                "scipy",
                "pandas",
                "scikit-learn",
                "transformers",
            )
        },
        "sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        "encoder_revision": REVISION if a.encoder else None,
        "files": {
            s: digest(s)
            for s in (a.dev, a.gold, a.judge, a.test_judge, a.test, a.families)
            if s
        },
        "validation_encounters": [],
    }
    features = extract(dev, a.encoder, a.cache, a.judge, a.conflicts)
    lookup = families(features, a.families)
    if a.test:
        rows = read(a.test)
        z = extract(rows, a.encoder, a.cache, a.test_judge, a.conflicts)
        held = families(z, a.families)
        if set(lookup.values()) & set(held.values()):
            raise ValueError("Train/test families intersect")
        jobs = [(set(lookup), set(held))]
    else:
        rows = dev
        jobs = grouped(lookup, a.folds, a.seed)
    outputs = {name: {} for name in ("ridge", "joint", "ties")}
    for i, (train, test) in enumerate(jobs):
        cfg["validation_encounters"].append(sorted(test, key=str))
        x, y = subset(features, train), subset(labels, train)
        if not a.test:
            z = subset(features, test)
        print(
            "Fitting split",
            i + 1,
            "train",
            len(train),
            "held out",
            len(test),
            flush=True,
        )
        outputs["ridge"].update(predict(x, y, z, "ridge", 40, 0, 0))
        net = fit(
            x,
            y,
            a.seed + i,
            epochs=a.epochs,
            pair_weight=a.pair_weight,
            relative_weight=a.relative_weight,
        )
        tied, raw = infer(net, z, a.margin, a.penalty)
        outputs["joint"].update(raw)
        outputs["ties"].update(tied)
        if a.test:
            torch.save(net.state_dict(), out / "joint.pt")
    cfg["prediction_sha256"] = {}
    for name, values in outputs.items():
        d = out / name
        d.mkdir()
        write(d / "prediction.jsonl", render(rows, values))
        cfg["prediction_sha256"][name] = digest(d / "prediction.jsonl")
    (out / "manifest.json").write_text(json.dumps(cfg, indent=2))
    if not a.test:
        reports = {}
        for name in outputs:
            try:
                reports[name] = evaluate(a.scorer, a.gold, out / name)
            except ValueError as exc:
                reports[name] = {"invalid": str(exc)}
                print(exc, file=sys.stderr)
        (out / "summary.json").write_text(json.dumps(reports, indent=2))
        if any("invalid" in r for r in reports.values()):
            raise SystemExit(
                "At least one model has undefined metrics. Inspect summary.json."
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dev", "gold", "out"):
        p.add_argument("--" + k, required=True)
    for k in ("test", "encoder", "families", "judge", "test-judge"):
        p.add_argument("--" + k)
    p.add_argument("--conflicts", action="store_true")
    p.add_argument("--cache", default="private/vectors.sqlite")
    p.add_argument("--scorer", default="official_scorer.py")
    for k, v in [
        ("folds", 5),
        ("epochs", 70),
        ("seed", 2027),
        ("margin", 0.05),
        ("penalty", 2.0),
        ("pair-weight", 0.35),
        ("relative-weight", 0.15),
    ]:
        p.add_argument("--" + k, type=type(v), default=v)
    run(p.parse_args())
