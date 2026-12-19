"""Retrieve evidence locally and persist private feature caches and aggregate diagnostics."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evidence import nli, uid
from features import segments, vectors
from grader import norm, read, write
from graph_retrieval import ARMS, EvidenceGraph, sources


def extract(rows, encoder, root, out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    groups = defaultdict(list)
    for k, docs in sources(rows).items():
        groups[k[:2], docs].append(k)
    texts = {
        s
        for (_, docs), ks in groups.items()
        for x in [t for _, t in docs] + [norm(k[2]) for k in ks]
        for s in segments(x)
    }
    vec = vectors(texts, encoder, "private/vectors.sqlite")
    ready = time.perf_counter()
    measurements = defaultdict(Counter)
    data = {m: {} for m in ARMS}
    todo = set()
    for (_, lang), docs in groups:
        keys = groups[(_, lang), docs]
        chunks = [segments(t) for _, t in docs]
        graph = EvidenceGraph(chunks, vec)
        report = measurements[lang]
        report.update(["graphs"])
        report.update(t for i, t, j in graph.triples)
        report["tagged"] += sum(bool(tags) for tags in graph.tags)
        report["linked"] += int((graph.support > 1 / len(docs)).sum())
        for k in keys:
            q = segments(norm(k[2]))
            report["queries"] += len(q)
            for arm in ARMS:
                indices, w, sim = graph.retrieve(q, arm)
                if arm == "dense":
                    control = indices
                if arm == "graph":
                    uniform = indices
                if arm == "consensus":
                    report["weight_changed"] += sum(
                        set(a) != set(b) for a, b in zip(uniform, indices)
                    )
                report[arm + "_changed"] += sum(
                    set(a) != set(b) for a, b in zip(control, indices)
                )
                packets = []
                for claim, ids in zip(q, indices):
                    pairs = [(graph.text[i], claim) for i in ids]
                    todo.update(pairs)
                    packets.append((pairs, w[ids]))
                coverage = sim.max(axis=0)
                data[arm][k] = (
                    packets,
                    [np.average(coverage, weights=w), coverage.min()],
                )
    built = time.perf_counter()
    run = nli(root)
    todo = sorted(todo, key=lambda p: (len(p[0]) + len(p[1]), p))
    scored = {}
    infer = time.perf_counter()
    for i in range(0, len(todo), 24):
        batch = todo[i : i + 24]
        scored.update(zip(batch, run(batch)))
        if i % 960 == 0:
            print(i, len(todo), flush=True)
    end = time.perf_counter()
    for arm, items in data.items():
        cache = []
        for k, (packets, cov) in items.items():
            a, b = np.stack(
                [
                    np.average([scored[p] for p in pairs], weights=w, axis=0)
                    for pairs, w in packets
                ]
            ).T
            cache.append(
                [uid(k), list(map(float, [a.mean(), a.min(), b.mean(), b.max(), *cov]))]
            )
        write(out / (arm + ".jsonl"), cache)
    stats = dict(
        languages=measurements,
        comparisons=len(todo),
        embedding_cache_seconds=ready - start,
        graph_retrieval_seconds=built - ready,
        load_seconds=infer - built,
        nli_seconds=end - infer,
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--out", type=Path, default=Path("private/graph"))
    p.add_argument("--template", default="private/system.jsonl")
    a = p.parse_args()
    extract(read(a.template), a.encoder, a.nli, a.out)
