"""Optional resumable Mac extraction for an authorized local template. No uploads."""

import gc
import sqlite3
from collections import defaultdict
from pathlib import Path

import torch

from evidence import nli, uid
from features import segments, vectors
from focused import plan, summarize
from grader import norm, read, write
from graph_retrieval import EvidenceGraph, sources
from mac_guard import Guard


def cached(pairs, db, run, guard):
    db.execute(
        "CREATE TABLE IF NOT EXISTS nli (id TEXT PRIMARY KEY, pos REAL, neg REAL)"
    )
    pred = {}
    todo = []
    for pair in pairs:
        row = db.execute("SELECT pos,neg FROM nli WHERE id=?", (uid(pair),)).fetchone()
        if row is None:
            todo.append(pair)
        else:
            pred[pair] = row
    for i in range(0, len(todo), 4):
        guard()
        batch = todo[i : i + 4]
        with db:
            for pair, (e, b) in zip(batch, run(batch), strict=True):
                pred[pair] = (float(e), float(b))
                db.execute("INSERT INTO nli VALUES (?,?,?)", (uid(pair), *pred[pair]))
        guard()
    return pred


def main():
    guard = Guard()
    torch.set_num_threads(2)
    folder = Path("private/metal")
    folder.mkdir(mode=0o700, exist_ok=True)
    dest = folder / "focus.jsonl"
    if dest.exists():
        raise FileExistsError("Already complete. Keep the existing result.")
    blocks = defaultdict(list)
    for k, docs in sources(read("private/system.jsonl")).items():
        blocks[k[:2], docs].append(k)
    texts = {
        s
        for (_, docs), keys in blocks.items()
        for text in [t for _, t in docs] + [norm(k[2]) for k in keys]
        for s in segments(text)
    }
    vec = vectors(
        texts,
        "models/e5",
        folder / "vectors.sqlite",
        device="mps",
        guard=guard,
        batch_size=4,
    )
    gc.collect()
    torch.mps.empty_cache()
    guard()
    run = nli(Path("models/nli"), "mps")
    db = sqlite3.connect(folder / "pairs-minilm-v1.sqlite")
    out = []
    try:
        for (_, docs), keys in blocks.items():
            guard()
            g = EvidenceGraph([segments(r) for i, r in docs], vec)
            for k in keys:
                qs = segments(norm(k[2]))
                data = plan(g, qs)
                pairs = sorted(
                    {(g.text[i], q) for q, row in zip(qs, data[0]) for i in row}
                )
                pred = cached(pairs, db, run, guard)
                out.append([uid(k), summarize(g, qs, data, pred)])
        guard()
        tmp = dest.with_suffix(".part")
        if tmp.exists():
            raise FileExistsError("Check incomplete local output")
        write(tmp, out)
        tmp.rename(dest)
        print("Completed", len(out), "answers. Keep all outputs private.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
