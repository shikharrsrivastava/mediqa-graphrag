"""How often does graph propagation change the evidence? Aggregate counts only."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from evidence import uid
from features import vectors
from grader import norm, read
from graph_retrieval import sources
from signed_graph import SignedGraph, clauses, select


def choices(g, qs, on, db):
    rows, logits, _, rels = g.plan_signed(qs, on)
    for q, ids, score, rel in zip(qs, rows, logits, rels, strict=True):
        probs = [
            db.execute(
                "SELECT pos,neg FROM nli WHERE id=?", (uid((g.text[i], q)),)
            ).fetchone()
            for i in ids
        ]
        if None in probs:
            raise ValueError("Incomplete pair cache. Finish signed_batch.py first.")
        picks, _, _ = select(ids, score, rel, probs)
        yield tuple(picks), {rel[i] for i in picks}


def audit(template, encoder, db):
    groups = defaultdict(list)
    for k, docs in sources(read(template)).items():
        groups[k[:2], docs].append(k)
    texts = {
        s
        for (_, docs), keys in groups.items()
        for t in [r for _, r in docs] + [norm(k[2]) for k in keys]
        for s in clauses(t)
    }
    vec = vectors(texts, encoder, "private/vectors.sqlite")
    totals = defaultdict(Counter)
    for ((_, lang), docs), keys in groups.items():
        g = SignedGraph([clauses(r) for _, r in docs], vec)
        c = totals[lang]
        for k in keys:
            qs = clauses(norm(k[2]))
            c["candidates"] += 1
            changed = False
            for (a, kinds), (b, _) in zip(
                choices(g, qs, True, db), choices(g, qs, False, db), strict=True
            ):
                c["clauses"] += 1
                c["different_top_one"] += int(a[0] != b[0])
                c["different_top_two_set"] += int(set(a) != set(b))
                c["selected_explicit_opposition"] += int("opposes" in kinds)
                c["selected_scope_mismatch"] += int("scope" in kinds)
                changed |= set(a) != set(b)
            c["candidates_changed_set"] += int(changed)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = p.parse_args()
    path = Path("private") / f"signed-{args.device}.sqlite"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        print(json.dumps(audit("private/system.jsonl", args.encoder, db), indent=2))
