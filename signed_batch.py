import argparse
import gc
import sqlite3
from collections import defaultdict
from pathlib import Path

from evidence import nli, uid
from features import vectors
from grader import norm, read, write
from graph_retrieval import sources
from mac_guard import Guard
from metal_batch import cached
from signed_graph import SignedGraph, clauses, summarize


def main(a):
    Path("private").mkdir(exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    guard = Guard() if a.device == "mps" else lambda: None
    groups = defaultdict(list)
    for k, rs in sources(read(a.template)).items():
        groups[k[:2], rs].append(k)
    texts = {
        s
        for (_, docs), keys in groups.items()
        for t in [r for _, r in docs] + [norm(k[2]) for k in keys]
        for s in clauses(t)
    }
    vec = vectors(
        texts,
        a.encoder,
        "private/vectors.sqlite",
        device=a.device,
        guard=guard,
        batch_size=24,
    )
    gc.collect()
    guard()
    plans = {}
    pairs = set()
    for (_, docs), ks in groups.items():
        guard()
        g = SignedGraph([clauses(r) for _, r in docs], vec)
        for k in ks:
            qs = clauses(norm(k[2]))
            for graph in [True, False]:
                data = g.plan_signed(qs, graph)
                plans[k, graph] = (g, qs, data)
                pairs.update((g.text[i], s) for s, row in zip(qs, data[0]) for i in row)
    print(len(groups), len(plans) // 2, len(pairs), flush=True)
    pairs = sorted(pairs, key=lambda p: (sum(map(len, p)), p))
    run = nli(a.nli, a.device)
    db = sqlite3.connect("private/signed-" + a.device + ".sqlite")
    lookup = {}
    try:
        for i in range(0, len(pairs), 960):
            guard()
            lookup.update(cached(pairs[i : i + 960], db, run, guard))
            print(len(lookup), flush=True)
    finally:
        db.close()
    for flag, name in [(True, "signed"), (False, "flat")]:
        out = [
            [uid(k), summarize(*v, lookup, flag)]
            for (k, on), v in plans.items()
            if on == flag
        ]
        write(a.out / (name + ".jsonl"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--template", default="private/system.jsonl")
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--out", type=Path, default=Path("private"))
    main(p.parse_args())
