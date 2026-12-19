"""Build an offline, fabricated graph diagnostic with source-level model traces."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence import nli
from features import vectors
from focused import choose, plan
from grader import norm
from graph_retrieval import EvidenceGraph
from polarity_probes import DIAGNOSTIC
from signed_check import stats
from signed_graph import SignedGraph, correct, relation, select


def build(root, judge=None):
    rows = [[norm(s) for s in line.split("|")] for line in DIAGNOSTIC]
    vec = vectors({s for row in rows for s in row}, root / "e5", ":memory:")
    run = nli(root / "nli")
    pairs = [(s, q) for q, *docs in rows for s in docs]
    minilm = np.vstack(
        [run(pairs[i : i + 24]) for i in range(0, len(pairs), 24)]
    ).reshape(16, 5, 2)
    models = {"MiniLM": minilm}
    if judge:
        models["Qwen 2.5 · 3B"] = np.array(
            [json.loads(x) for x in judge.read_text().splitlines()]
        )
    for p in models.values():
        stats(p)
    output = []
    for i, (q, *docs) in enumerate(rows):
        order = np.random.default_rng(2027 + i // 2).permutation(5)
        docs = [[docs[j]] for j in order]
        base = EvidenceGraph(docs, vec)
        sg = SignedGraph(docs, vec)
        ids, l, _ = plan(base, [q])
        sel, _ = choose(ids[0], l[0], minilm[i, order][ids[0]])
        entry = {
            "q": q,
            "docs": sg.text,
            "relation": [relation(q, s) for s in sg.text],
            "label": order.tolist(),
            "old": ids[0, sel].tolist(),
            "edges": sg.edges,
            "models": {},
        }
        for model, probs in models.items():
            p = probs[i, order]
            adj = [correct(v, kind).tolist() for kind, v in zip(entry["relation"], p)]
            part = {"raw": p.tolist(), "adjusted": adj}
            for name, on in [("flat", False), ("signed", True)]:
                idx, z, _, rel = sg.plan_signed([q], on)
                part[name] = select(idx[0], z[0], rel[0], p[idx[0]])[0].tolist()
            entry["models"][model] = part
        output.append(entry)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--qwen25", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.models, args.qwen25)
    args.output.write_text(
        Path("signed_template.html")
        .read_text()
        .replace(
            "__ROWS__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        )
    )
