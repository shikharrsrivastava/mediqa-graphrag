"""Cache reranked evidence summaries privately. Batch unique directed pairs."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evidence import nli, uid
from evidence_search import choose, shortlist
from features import segments, vectors
from grader import norm, read, write
from graph_retrieval import EvidenceGraph, sources


def extract(a):
    t = time.perf_counter()
    groups = defaultdict(list)
    for k, rs in sources(read(a.template)).items():
        groups[k[:2], rs].append(k)
    vec = vectors(
        {
            s
            for (_, docs), keys in groups.items()
            for text in [r for _, r in docs] + [norm(k[2]) for k in keys]
            for s in segments(text)
        },
        a.encoder,
        "private/vectors.sqlite",
    )
    plans = {}
    pairs = set()
    for (_, docs), keys in groups.items():
        g = EvidenceGraph([segments(r) for _, r in docs], vec)
        for k in keys:
            q = segments(norm(k[2]))
            idx, w, sim = shortlist(g, q)
            plans[k] = (g, q, idx, w, sim)
            pairs.update((g.text[i], s) for row, s in zip(idx, q) for i in row)
    pairs = sorted(pairs, key=lambda p: (len(p[0]) + len(p[1]), p))
    run = nli(a.nli, a.device)
    start = time.perf_counter()
    pred = {}
    for i in range(0, len(pairs), a.batch):
        block = pairs[i : i + a.batch]
        pred.update(zip(block, run(block)))
        if i % (a.batch * 40) == 0:
            print(i, len(pairs), flush=True)
    end = time.perf_counter()
    counts = Counter()
    out = []
    for k, (g, q, idx, w, sim) in plans.items():
        probs = []
        for j, s in enumerate(q):
            p = np.stack([pred[g.text[i], s] for i in idx[j]])
            picked = choose(g, idx[j], w[j], sim[j], p)
            counts[k[1] + "-" + str(len(picked))] += 1
            probs.append(
                np.mean([[v["support"], v["contradiction"]] for v in picked], axis=0)
            )
        e, b = np.array(probs).T
        cov = sim.max(axis=0)
        out.append(
            [
                uid(k),
                list(
                    map(
                        float,
                        [
                            e.mean(),
                            e.min(),
                            b.mean(),
                            b.max(),
                            np.average(cov, weights=1 + g.support),
                            cov.min(),
                        ],
                    )
                ),
            ]
        )
    write(a.out, out)
    print(
        json.dumps(
            dict(
                queries=counts,
                pairs=len(pairs),
                cases=len(out),
                setup=start - t,
                inference=end - start,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--template", default="private/system.jsonl")
    p.add_argument("--out", default="private/search.jsonl")
    extract(p.parse_args())
