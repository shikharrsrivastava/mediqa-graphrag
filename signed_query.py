"""Trace source choices with one short, evidence-grounded explanation per clause."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence import nli
from features import vectors
from focused_query import parse
from mac_guard import Guard, batches
from signed_graph import SignedGraph, clauses, select


def verdict(scores):
    support, denial = scores
    return ["supports", "unclear", "contradicts"][
        np.argmax([support, 1 - support - denial, denial])
    ]


def explain(records):
    votes = {x["interpretation"] for x in records}
    if {"supports", "contradicts"} <= votes:
        return "Conflicting evidence. Review both sources."
    if len(votes) > 1 or "unclear" in votes or len(records) < 2:
        return "Insufficient agreement for a verdict."
    return (
        "Both passages support the claim."
        if "supports" in votes
        else "Both passages contradict the claim."
    )


def trace(g, qs, numbers, run, guard):
    ids, logits, cosine, rel = g.plan_signed(qs)
    for q, row, l, c, kinds in zip(qs, ids, logits, cosine, rel, strict=True):
        pairs = [(g.text[j], q) for j in row]
        p = np.vstack([run(b) for b in batches(pairs, guard)])
        chosen, w, adjusted = select(row, l, kinds, p)
        items = []
        for j, weight, adj in zip(chosen, w, adjusted, strict=True):
            raw = p[list(row).index(j)]
            items.append(
                {
                    "source": numbers[g.src[j]],
                    "passage": g.text[j],
                    "weight": float(weight),
                    "cosine": float(c[j]),
                    "context": str(kinds[j]),
                    "model": verdict(raw),
                    "interpretation": verdict(adj),
                }
            )
        yield {"claim": q, "evidence": items, "review": explain(items)}


def main(a):
    guard = Guard() if a.device == "mps" else lambda: None
    data = (
        json.loads(a.input.read_text())
        if a.input
        else {
            "claim": "The right ankle is painful.",
            "references": [
                "The right wrist is painful.",
                "The right ankle hurts.",
                "Pain is absent in the right ankle.",
            ],
        }
    )
    qs, docs, numbers = parse(data)
    parts = [s for q in qs for s in clauses(q)]
    docs = [[s for t in doc for s in clauses(t)] for doc in docs]
    vec = vectors(
        {t for d in docs + [parts] for t in d},
        a.models / "e5",
        ":memory:",
        device=a.device,
        guard=guard,
    )
    g = SignedGraph(docs, vec)
    print(
        json.dumps(
            list(trace(g, parts, numbers, nli(a.models / "nli", a.device), guard)),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--input", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    main(p.parse_args())
