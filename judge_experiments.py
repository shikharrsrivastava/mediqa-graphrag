"""Replay the two CPU ablations on existing panel and inner-fold predictions."""

import argparse
import subprocess
import sys
from pathlib import Path

from experiment import evaluate
from grader import SCORER, digest

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["ties", "augment"])
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--inner", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Scorer changed")
    baseline = Path(f"runs/opt{args.seed}/selected/prediction.jsonl")
    if not baseline.is_file():
        p.error("Run stack.py first per OPTIMIZATION.md")
    subprocess.run(
        [
            sys.executable,
            args.method + ".py",
            "--seed",
            str(args.seed),
            "--inner",
            args.inner,
            "--out",
            str(args.out),
        ],
        check=True,
    )
    control = "0" if args.method == "ties" else "control"
    if digest(args.out / control / "prediction.jsonl") != digest(baseline):
        raise ValueError("Control does not reproduce the selected stack")
    modes = ["4", "8"] if args.method == "ties" else ["half", "full", "fixed"]
    for m in modes:
        evaluate("official_scorer.py", "private/ratings.jsonl", args.out / m)
