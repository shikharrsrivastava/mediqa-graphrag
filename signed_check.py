"""Local comparison on synthetic examples only. Writes aggregate metrics."""

import argparse
import json
from pathlib import Path

import numpy as np

from challenge import EXTRA
from evidence import nli
from features import vectors
from focused import choose, plan
from grader import norm
from graph_retrieval import EvidenceGraph
from mac_guard import Guard, batches
from polarity_probes import DIAGNOSTIC
from retrieval_probes import CASES
from signed_graph import SignedGraph, correct, relation, select


def stats(p):
    p = np.array(p)
    if (
        p.shape != (16, 5, 2)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.sum(-1).max() > 1.0001
    ):
        raise ValueError("Invalid probability cache")
    margin = p[:, :, 0] - p[:, :, 1]
    cls = np.stack([p[:, :, 0], 1 - p.sum(-1), p[:, :, 1]], axis=-1).argmax(-1)
    return {
        "support_over_denial": int((margin[:, 0] > margin[:, 1]).sum()),
        "support": int((cls[:, 0] == 0).sum()),
        "denial": int((cls[:, 1] == 2).sum()),
        "neutral": int((cls[:, 2:] == 1).sum()),
        "correct": int((cls == [0, 2, 1, 1, 1]).sum()),
    }


def evaluate(rows, vec, probs):
    hits = {k: [] for k in ["focused", "flat", "signed"]}
    for i, ((q, *docs), p) in enumerate(zip(rows, probs, strict=True)):
        order = np.random.default_rng(2027 + (i // 2) % 12).permutation(len(docs))
        documents = [[docs[j]] for j in order]
        g = EvidenceGraph(documents, vec)
        idx, l, _ = plan(g, [q])
        picked, _ = choose(idx[0], l[0], p[order][idx[0]])
        methods = {"focused": idx[0, picked]}
        sg = SignedGraph(documents, vec)
        for name, on in [("flat", False), ("signed", True)]:
            idx, l, _, rel = sg.plan_signed([q], on)
            methods[name] = select(idx[0], l[0], rel[0], p[order][idx[0]])[0]
        for name, sel in methods.items():
            hits[name].append(int(sum(order[sel] < 2)))
    return {
        k: {"en": sum(v[::2]), "zh": sum(v[1::2]), "total": sum(v), "both": v.count(2)}
        for k, v in hits.items()
    }


def main(a):
    guard = Guard() if a.device == "mps" else lambda: None
    rows = [[norm(x) for x in row.split("|")] for row in CASES + EXTRA + DIAGNOSTIC]
    vec = vectors(
        {s for row in rows for s in row},
        a.models / "e5",
        ":memory:",
        device=a.device,
        batch_size=24,
        guard=guard,
    )
    run = nli(a.models / "nli", a.device)
    pairs = [(s, q) for q, *docs in rows for s in docs]
    probs = np.vstack([run(b) for b in batches(pairs, guard)]).reshape(len(rows), 5, 2)
    cut = len(CASES) + len(EXTRA)
    report = {
        "device": a.device,
        "original": evaluate(rows[:cut], vec, probs[:cut]),
        "new": evaluate(rows[cut:], vec, probs[cut:]),
    }
    models = {"minilm": probs[cut:]}
    if a.judge:
        models["optional_judge"] = np.array(
            [json.loads(line) for line in a.judge.read_text().splitlines()]
        )
    for name, p in models.items():
        adj = [
            [correct(v, relation(q, s)) for s, v in zip(docs, row, strict=True)]
            for (q, *docs), row in zip(rows[cut:], p, strict=True)
        ]
        report[name] = {
            "raw": stats(p),
            "scoped": stats(adj),
            "retrieval": evaluate(rows[cut:], vec, p),
        }
    print(json.dumps(report, indent=2))
    if a.out:
        a.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--judge", type=Path)
    p.add_argument("--out", type=Path)
    main(p.parse_args())
