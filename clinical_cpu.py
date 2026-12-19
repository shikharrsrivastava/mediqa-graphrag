"""Reproduce the development control with rule segmentation and MiniLM."""

import sqlite3
from pathlib import Path

from clinical import prepare
from clinical_score import run
from evidence import nli
from features import vectors
from grader import read
from metal_batch import cached


def judge(pairs):
    db = sqlite3.connect("private/clinical-cpu.sqlite")
    out = {}
    model = nli(Path("models/nli"))
    try:
        for i in range(0, len(pairs), 960):
            out.update(cached(pairs[i : i + 960], db, model, lambda: None))
            print(len(out), flush=True)
    finally:
        db.close()
    return out


if __name__ == "__main__":
    arms, stats = prepare(
        read("private/system.jsonl"),
        lambda items: dict.fromkeys(items, ""),
        lambda texts: vectors(texts, "models/e5", "private/vectors.sqlite"),
        judge,
    )
    arms.update({k + "-rank": v for k, v in list(arms.items())})
    run("models/e5", arms, Path("private/clinical-cpu"))
