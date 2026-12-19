"""Remove each reference in turn, rebuild and measure top-passage stability."""

import argparse
import json
from collections import Counter, defaultdict

from features import segments, vectors
from grader import norm, read
from graph_retrieval import ARMS, EvidenceGraph, sources


def test(rows, encoder):
    groups = defaultdict(list)
    for k, docs in sources(rows).items():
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
    totals = defaultdict(Counter)
    for ((e, l), docs), ks in groups.items():
        passages = [segments(t) for _, t in docs]
        q = [s for k in ks for s in segments(norm(k[2]))]
        full = EvidenceGraph(passages, vec)
        original = {m: full.retrieve(q, m)[0] for m in ARMS}
        for j in range(len(passages)):
            sub = EvidenceGraph(passages[:j] + passages[j + 1 :], vec)
            for m in ARMS:
                a = totals[l + "-" + m]
                changed = sub.retrieve(q, m)[0]
                for old, new in zip(original[m], changed):
                    a["queries"] += 1
                    same = int(full.text[old[0]] == sub.text[new[0]])
                    a["same"] += same
                    if full.src[old[0]] != j:
                        a["retained"] += 1
                        a["same_if_retained"] += same
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    args = p.parse_args()
    print(json.dumps(test(read("private/system.jsonl"), args.encoder), indent=2))
