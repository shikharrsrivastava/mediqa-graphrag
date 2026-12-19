import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from evidence import nli, uid
from features import segments, vectors
from focused import plan, summarize
from grader import norm, read, write
from graph_retrieval import EvidenceGraph, sources


def main(a):
    grouped = defaultdict(list)
    for k, docs in sources(read(a.template)).items():
        grouped[k[:2], docs].append(k)
    vec = vectors(
        {
            s
            for (_, docs), ks in grouped.items()
            for d in [r for _, r in docs] + [norm(k[2]) for k in ks]
            for s in segments(d)
        },
        a.encoder,
        "private/vectors.sqlite",
    )
    plans = {}
    pairs = set()
    for (_, docs), ks in grouped.items():
        g = EvidenceGraph([segments(r) for _, r in docs], vec)
        for k in ks:
            qs = segments(norm(k[2]))
            for dense in [False, True]:
                res = plan(g, qs, dense)
                plans[k, dense] = (g, qs, res)
                pairs.update((g.text[i], s) for s, row in zip(qs, res[0]) for i in row)
    pairs = sorted(pairs, key=lambda p: (sum(map(len, p)), p))
    run = nli(a.nli)
    pred = {}
    start = time.monotonic()
    for i in range(0, len(pairs), 24):
        batch = pairs[i : i + 24]
        pred.update(zip(batch, run(batch)))
        if i % 960 == 0:
            print(i, len(pairs), round(time.monotonic() - start, 1), flush=True)
    for dense, name in [(False, "focus"), (True, "stratdense")]:
        out = [
            [uid(k), summarize(*v, pred, dense)]
            for (k, d), v in plans.items()
            if d == dense
        ]
        assert np.isfinite([x for _, x in out]).all()
        write(a.out / (name + ".jsonl"), out)
    print(len(pairs), len(out), time.monotonic() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--template", default="private/system.jsonl")
    p.add_argument("--out", type=Path, default=Path("private"))
    main(p.parse_args())
