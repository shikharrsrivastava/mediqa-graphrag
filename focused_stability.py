"""Aggregate top-one stability before MiniLM. Never log clinical text."""

import argparse
import json
from collections import Counter, defaultdict

from features import segments, vectors
from focused import plan
from grader import norm, read
from graph_retrieval import EvidenceGraph, sources


def evaluate(rows, encoder):
    blocks = defaultdict(list)
    for k, docs in sources(rows).items():
        blocks[k[:2], docs].extend(segments(norm(k[2])))
    vec = vectors(
        {
            s
            for (_, docs), qs in blocks.items()
            for s in qs + [s for i, r in docs for s in segments(r)]
        },
        encoder,
        "private/vectors.sqlite",
    )
    report = defaultdict(Counter)
    for ((_, lang), docs), qs in blocks.items():

        def ranks(subset):
            g = EvidenceGraph([segments(r) for i, r in subset], vec)
            _, l, _ = plan(g, qs)
            prev = g.scores(qs, "consensus")[0]
            return {
                name: [(subset[g.src[i]][0], g.text[i]) for i in values.argmax(1)]
                for name, values in [("old", prev), ("new", l)]
            }

        original = ranks(docs)
        for j, (author, _) in enumerate(docs):
            reduced = ranks(docs[:j] + docs[j + 1 :])
            for name, before in original.items():
                h = report[lang + "-" + name]
                for a, b in zip(before, reduced[name]):
                    if a[0] != author:
                        h["eligible"] += 1
                        h["unchanged"] += int(a == b)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    args = p.parse_args()
    print(json.dumps(evaluate(read("private/system.jsonl"), args.encoder)))
