"""Run local CPU retrieval on a private JSON object with claim and references."""

import argparse
import json
from pathlib import Path

from evidence import nli
from features import segments, vectors
from focused import choose, match, plan
from grader import norm
from graph_retrieval import EvidenceGraph


def parse(data):
    if not isinstance(data.get("references"), list) or not isinstance(
        data.get("claim"), str
    ):
        raise ValueError("Supply a claim string and one reference string per source")
    claim = norm(data["claim"])
    if not claim:
        raise ValueError("Empty query")
    docs = []
    numbers = []
    for i, r in enumerate(data["references"], 1):
        if r is None:
            continue
        if not isinstance(r, str):
            raise ValueError("Expected text")
        if norm(r) and norm(r) != claim:
            docs.append(segments(norm(r)))
            numbers.append(i)
    if len(docs) < 2:
        raise ValueError("Need at least two non-self sources")
    return segments(claim), docs, numbers


def retrieve(data, encoder, root):
    qs, docs, numbers = parse(data)
    vec = vectors(
        {s for d in docs + [qs] for s in d}, encoder, "private/vectors.sqlite"
    )
    g = EvidenceGraph(docs, vec)
    ids, logits, similarity = plan(g, qs)
    run = nli(root)
    for q, row, l, sim in zip(qs, ids, logits, similarity):
        prob = run([(g.text[i], q) for i in row])
        sel, w = choose(row, l, prob)
        result = []
        for j, mass in zip(sel, w):
            i = row[j]
            result.append(
                dict(
                    source=numbers[g.src[i]],
                    sentence=g.text[i],
                    weight=float(mass),
                    cosine=float(sim[i]),
                    context_feature=match(q, g.text[i]),
                    support=float(prob[j, 0]),
                    contradiction=float(prob[j, 1]),
                )
            )
        yield dict(query=q, evidence=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    a = p.parse_args()
    print(
        json.dumps(
            list(retrieve(json.loads(a.input.read_text()), a.encoder, a.nli)),
            ensure_ascii=False,
            indent=2,
        )
    )
