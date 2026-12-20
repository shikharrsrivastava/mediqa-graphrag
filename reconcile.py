"""Exploratory transfer of a second model to the pre-specified bilingual combination."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from grader import read
from run_transfer import report
from screen import cluster
from transfer_model import quant
from transfer_score import measure, panels


def merge(panel, a, b):
    out = defaultdict(dict)
    for groups, *_ in panel.values():
        x, y = [np.array([[v[k] for k in g] for g in groups]) for v in (a, b)]
        members = x[:, :, None] == x[:, None, :]
        pooled = (members @ y[:, :, None])[:, :, 0] / members.sum(2)
        # Retain the primary case calibration in both conditional adjustments.
        delta = pooled - pooled.mean(1, keepdims=True)
        aligned = x.mean(1, keepdims=True) + delta
        replace = (np.ptp(x, axis=1) == 0) & (np.ptp(y, axis=1) > 0.1)
        independent = y - y.mean(1, keepdims=True) + x.mean(1, keepdims=True)
        for name, s in [
            ("pool", 0.7 * x + 0.3 * aligned),
            ("replace", np.where(replace[:, None], independent, x)),
            ("blend", cluster((x + y) / 2, 0.035)),
        ]:
            out[name].update(zip([k for g in groups for k in g], quant(s).ravel()))
    return out


def run(src, d):
    panel = panels(
        read(src / "private/system.jsonl"),
        read(src / "private/ratings.jsonl"),
        src / "official_scorer.py",
    )
    keys = [k for g, *_ in panel.values() for b in g for k in b]
    for suffix, f in [("", "combined"), ("strict", "family")]:
        out = d / ("reconcile" + suffix)
        out.mkdir()
        for seed in (2027, 73):

            def load(folder, name, seed=seed):
                with np.load(d / folder / f"pred{seed}.npz") as data:
                    return dict(zip(keys, data[name], strict=True))

            base = load(f, "submitted_recipe")
            for folder in ("first", "ablate"):
                assert load(folder + suffix, "submitted_recipe") == base
            primary = load(f, "combined")
            en = load("first" + suffix, "dense")
            zh = load("ablate" + suffix, "without_sent")
            other = {k: en[k] if k[1] == "en" else zh[k] for k in keys}
            t = time.perf_counter()
            runs = merge(panel, primary, other)
            log = {"fit_sec": time.perf_counter() - t, "runs": {}}
            runs.update(combined=primary, submitted_recipe=base)
            print(suffix, seed, flush=True)
            for n, v in runs.items():
                t = time.perf_counter()
                z = measure(panel, v, detail=True)
                dt = time.perf_counter() - t
                log["runs"][n] = {"metrics": z, "screen_sec": dt}
                report(n, z, dt)
            (out / f"metrics{seed}.json").write_text(json.dumps(log, indent=2))
            np.savez_compressed(
                out / f"pred{seed}.npz",
                **{n: [v[k] for k in keys] for n, v in runs.items()},
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
