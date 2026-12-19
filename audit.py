"""Report aggregate template structure and an optional English weighting stress test."""

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from grader import AXES, axes, index, key, read, references


def audit(rows):
    index(rows)
    refs = references(rows)
    for l in ["en", "zh"]:
        subset_rows = [r for r in rows if r["lang"] == l]
        n = len({r["encounter_id"] for r in subset_rows})
        candidates = {key(r)[:4] for r in subset_rows}
        print(
            l,
            n,
            "encounters,",
            len(subset_rows),
            "rows,",
            len(candidates),
            "candidate keys",
        )
        print(
            "number of usable distinct references -> candidates",
            dict(Counter(len(refs.get(k, [])) for k in candidates)),
        )
        for m in axes(l):
            sizes = Counter(
                k[0] for k in {key(r)[:-1] for r in subset_rows if r["metric"] == m}
            )
            people = Counter(sizes.values())
            print(
                m,
                "authors per encounter -> encounters",
                dict(people),
                "total pairs",
                sum(comb(n, 2) for n in sizes.values()),
            )
    print(
        "encounter IDs shared by EN and ZH",
        len(
            set.intersection(
                *[
                    {r["encounter_id"] for r in rows if r["lang"] == l}
                    for l in ["en", "zh"]
                ]
            )
        ),
    )


def stress(path):
    scores = json.loads(Path(path).read_text())
    parts = [scores["ALL-en-" + m + "-pairwise_accuracy"] for m in AXES]
    test_like = np.average(parts, weights=[15, 3, 3, 3])
    current = scores["ALL-en-ALL-3scoring-mean"]
    if current < -1:
        raise ValueError("Undefined score")
    estimate = current + (test_like - scores["ALL-en-ALL-pairwise_accuracy"]) / 3
    print(
        path,
        "EN official dev / hypothetical reweighted dev",
        round(current, 5),
        round(estimate, 5),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template")
    p.add_argument("scores", nargs="*")
    a = p.parse_args()
    audit(read(a.template))
    for path in a.scores:
        stress(path)
