"""Label-free, source-balanced graph alignment and explicit conflict features."""

import argparse
from collections import defaultdict

import numpy as np

from conflicts import states
from evidence import uid
from features import segments, vectors
from focused import facets, plan
from grader import norm, read, write
from graph_retrieval import EvidenceGraph, soft, sources


def opposite(q, s):
    a, b = states(q), states(s)
    if (facets(q)[0] ^ facets(s)[0]) & {"relative", "hypothetical", "history"}:
        return False
    return any(a[k] != b[k] for k in a.keys() & b.keys() if k[1] != "side")


def align(g, qs):
    ids, l, sim = plan(g, qs)
    conflict = np.array([[opposite(q, s) for s in g.text] for q in qs])
    # Match every candidate sentence to one sentence per reference and vice versa.
    weights = soft(np.take_along_axis(l, ids, axis=1))
    similarity = np.clip((sim - 0.65) / 0.35, 0, 1)
    support = similarity * (1 - conflict)

    def weighted(x):
        return (weights * np.take_along_axis(x, ids, axis=1)).sum(1)

    pos = weighted(support)
    neg = weighted(similarity * conflict)
    cover = support.max(0)
    balanced = np.array(
        [
            np.average(cover[g.src == i], weights=1 + g.support[g.src == i])
            for i in np.unique(g.src)
        ]
    )
    return np.array(
        [pos.mean(), pos.min(), neg.mean(), neg.max(), balanced.mean(), balanced.min()]
    )


def main(encoder):
    groups = defaultdict(list)
    for k, docs in sources(read("private/system.jsonl")).items():
        groups[k[:2], docs].append(k)
    vec = vectors(
        {
            s
            for (_, docs), ks in groups.items()
            for t in [r for _, r in docs] + [norm(k[2]) for k in ks]
            for s in segments(t)
        },
        encoder,
        "private/vectors.sqlite",
    )
    prev = dict(read("private/focus.jsonl"))
    out = []
    for (_, docs), ks in groups.items():
        g = EvidenceGraph([segments(r) for i, r in docs], vec)
        for k in ks:
            x = align(g, segments(norm(k[2])))
            out.append([uid(k), (0.5 * x + 0.5 * np.array(prev[uid(k)])).tolist()])
    write("private/alignment.jsonl", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    main(p.parse_args().encoder)
