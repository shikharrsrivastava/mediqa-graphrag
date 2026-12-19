"""Bounded CPU/MPS comparison using only synthetic prompts, never patient records."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from challenge import EXTRA
from evidence import nli
from features import vectors
from focused import choose, plan
from grader import norm
from graph_retrieval import EvidenceGraph
from mac_guard import Guard
from retrieval_probes import CASES


def trial(rows, device, root, guard):
    guard()
    start = time.monotonic()
    vec = vectors(
        {t for row in rows for t in row},
        root / "e5",
        ":memory:",
        device=device,
        batch_size=4,
        guard=guard,
    )
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    guard()
    enc = time.monotonic() - start
    run = nli(root / "nli", device)
    guard()
    begin = time.monotonic()
    found = []
    probs = []
    hits = 0
    for i, (q, *docs) in enumerate(rows):
        guard()
        order = np.random.default_rng(2027 + (i // 2) % 12).permutation(len(docs))
        g = EvidenceGraph([[docs[j]] for j in order], vec)
        ids, l, _ = plan(g, [q])
        pairs = [(g.text[j], q) for j in ids[0]]
        parts = []
        for k in range(0, len(pairs), 4):
            guard()
            parts.append(run(pairs[k : k + 4]))
            guard()
        p = np.vstack(parts)
        sel, _ = choose(ids[0], l[0], p)
        selected = order[ids[0, sel]]
        hits += int((selected < 2).sum())
        found.append(sorted(selected.tolist()))
        probs.extend(p)
    return (
        dict(
            device=device,
            hits=hits,
            available=len(rows) * 2,
            embedding_with_load_s=round(enc, 3),
            retrieval_and_nli_s=round(time.monotonic() - begin, 3),
            total_s=round(time.monotonic() - start, 3),
        ),
        found,
        np.stack(probs),
    )


def main(a):
    torch.set_num_threads(2)
    rows = [[norm(s) for s in t.split("|")] for t in (CASES + EXTRA)[: a.count]]
    guard = (lambda: None) if a.cpu_only else Guard()
    cpu, c, p = trial(rows, "cpu", a.models, guard)
    print(cpu, flush=True)
    if a.cpu_only:
        return
    gc.collect()
    gpu, g, r = trial(rows, "mps", a.models, guard)
    guard()
    report = dict(
        cpu=cpu,
        metal=gpu,
        top_two_sets_changed=sum(i != j for i, j in zip(c, g)),
        max_abs_nli_change=float(abs(p - r).max()),
        peak_sampled_driver_mib=round(guard.peak / 1024**2),
    )
    name = Path("metal-result-" + str(time.time_ns()) + ".json")
    name.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report, "Saved", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--count", type=int, choices=(4, 48), default=4)
    parser.add_argument("--models", type=Path, default=Path("models"))
    main(parser.parse_args())
