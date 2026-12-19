"""Build a new control and challenger from verified inputs. Never make a submission."""

import os
import subprocess
import sys
from pathlib import Path

from experiment import evaluate
from grader import SCORER, digest, read, write
from select_runs import select


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def replay():
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false"
    )
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Unexpected scorer")
    for dest in [
        "private/claims.jsonl",
        "private/nli.jsonl",
        *(
            f"runs/{n}{s}"
            for s in (2027, 73)
            for n in ("cache", "panel", "aug", "claims")
        ),
    ]:
        if Path(dest).exists():
            raise FileExistsError("Use a clean project copy. Already exists: " + dest)
    run("leakage.py")
    run("evidence.py", "models/nli", "private/nli.jsonl")
    run("claims.py")
    for seed in (2027, 73):
        inner = Path(f"runs/cache{seed}")
        base = Path(f"runs/aug{seed}")
        new = Path(f"runs/claims{seed}")
        run("panel.py", "--seed", seed, "--out", f"runs/panel{seed}")
        run("inner_cache.py", "--seed", seed, "--out", inner)
        run("augment.py", "--seed", seed, "--inner", inner, "--out", base)
        dest = base / "bilingual"
        dest.mkdir()
        rows = select(
            read("private/system.jsonl"),
            read(base / "fixed/prediction.jsonl"),
            read(base / "half/prediction.jsonl"),
        )
        write(dest / "prediction.jsonl", rows)
        evaluate("official_scorer.py", "private/ratings.jsonl", dest)
        run("claim_eval.py", "--seed", seed, "--inner", inner, "--out", new)
    run(
        "compare.py",
        "private/ratings.jsonl",
        "runs/aug2027/bilingual",
        "runs/claims2027",
        "--scorer",
        "official_scorer.py",
        "--draws",
        500,
        "--summary",
        "runs/claims2027/paired.json",
        "--sensitivity-template",
        "private/system.jsonl",
    )
    run("decision.py", "runs/claims2027/paired.json")


if __name__ == "__main__":
    replay()
