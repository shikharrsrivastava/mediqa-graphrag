"""Merge nearby predicted scores within each case. Does not read human labels."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from grader import index, read, render, write


def pool(rows, gap, high_tie_gap=None):
    blocks = defaultdict(dict)
    for k, r in index(rows).items():
        v = float(r["value"])
        b = blocks[k[0], k[1], k[4]]
        if not 0 <= v <= 1 or b.setdefault(k[:-1], v) != v:
            raise ValueError("Invalid scores")
    result = {}
    for (_, _, metric), b in blocks.items():
        threshold = (
            high_tie_gap
            if high_tie_gap is not None and metric in ("disagree", "relevance")
            else gap
        )
        # Complete linkage on the line. A chain of small gaps cannot merge distant endpoints.
        groups = [[k] for k in sorted(b, key=b.get)]
        while len(groups) > 1:
            width, i = min(
                (b[right[-1]] - b[left[0]], i)
                for i, (left, right) in enumerate(zip(groups, groups[1:]))
            )
            if width > threshold:
                break
            groups[i] += groups.pop(i + 1)
        for group in groups:
            v = mean(b[k] for k in group)
            result.update(dict.fromkeys(group, v))
    return render(rows, result)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("predictions")
    p.add_argument("out", type=Path)
    p.add_argument("--gap", type=float, default=0.095)
    p.add_argument("--high-tie-gap", type=float)
    p.add_argument("--gold")
    p.add_argument("--scorer", default="official_scorer.py")
    a = p.parse_args()
    output = pool(read(a.predictions), a.gap, a.high_tie_gap)
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "prediction.jsonl", output)
    if a.gold:
        from experiment import evaluate
        from grader import SCORER, digest

        if digest(a.scorer) != SCORER:
            raise ValueError("Scorer changed")
        evaluate(a.scorer, a.gold, a.out)
