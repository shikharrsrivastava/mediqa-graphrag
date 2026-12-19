"""Bidirectional sentence evidence using frozen local models only."""

import argparse
from pathlib import Path

import numpy as np

from evidence import nli, uid
from grader import norm, read, references, write


def match(c, r, vec):
    a, b = np.stack([vec[s] for s in c]), np.stack([vec[s] for s in r])
    sim = a @ b.T
    return [(r[j], s) for s, j in zip(c, sim.argmax(1))], [
        (c[j], s) for s, j in zip(r, sim.argmax(0))
    ]


def aggregate(fwd, back, pred):
    a, b = np.stack([pred[k] for k in fwd]).T
    cover = np.array([pred[k][0] for k in back])
    return [
        float(v)
        for v in (a.mean(), a.min(), b.mean(), b.max(), cover.mean(), cover.min())
    ]


def extract(rows, encoder, root, out):
    from features import segments, vectors

    refs = references(rows)
    if set(refs) != {
        (r["encounter_id"], r["lang"], r["candidate"], r["candidate_author_id"])
        for r in rows
    }:
        raise ValueError("Incomplete references")
    chunks = {
        k: (segments(norm(k[2])), sorted({s for t in rs for s in segments(t)}))
        for k, rs in refs.items()
    }
    vec = vectors(
        {s for parts in chunks.values() for part in parts for s in part},
        encoder,
        "private/vectors.sqlite",
    )
    pairs = {k: match(c, r, vec) for k, (c, r) in chunks.items()}
    todo = sorted(
        {p for groups in pairs.values() for g in groups for p in g},
        key=lambda p: (len(p[0]) + len(p[1]), p),
    )
    run = nli(root)
    pred = {}
    for i in range(0, len(todo), 24):
        batch = todo[i : i + 24]
        pred.update(zip(batch, run(batch)))
        if i % 960 == 0:
            print(i, len(todo), flush=True)
    write(out, [[uid(k), aggregate(f, b, pred)] for k, (f, b) in pairs.items()])
    print(len(pairs), len(todo), flush=True)


def load(rows, path):
    data = read(path)
    cache = dict(data)
    keys = references(rows)
    if len(data) != len(cache) or set(cache) != {uid(k) for k in keys}:
        raise ValueError("Evidence does not match template")
    x = np.array(list(cache.values()))
    if x.shape != (len(keys), 6) or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Invalid scores")
    return {k: np.array(cache[uid(k)]) for k in keys}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--template", default="private/system.jsonl")
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--out", default="private/claims.jsonl")
    a = p.parse_args()
    extract(read(a.template), a.encoder, a.nli, a.out)
