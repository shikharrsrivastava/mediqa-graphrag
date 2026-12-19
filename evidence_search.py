"""Graph shortlist and inference reranking with reproducible evidence citations."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence import nli
from features import segments, vectors
from grader import norm
from graph_retrieval import EvidenceGraph
from retrieval_probes import CASES


def shortlist(g, q):
    score, _, sim = g.scores(q, "consensus")
    score = score / score.max(axis=1, keepdims=True)
    ids = np.argsort(-score, axis=1, kind="stable")[:, :5]
    return ids, score, sim


def choose(g, idx, graph, sim, p):
    if not np.isfinite(p).all():
        raise ValueError("Invalid probabilities")
    values = 0.6 * p.sum(axis=1) + 0.25 * graph[idx] + 0.15 * sim[idx]
    picked = []
    seen = set()
    for j in np.argsort(-values, kind="stable"):
        i = int(idx[j])
        src = int(g.src[i])
        if src in seen:
            continue
        seen.add(src)
        picked.append(
            dict(
                source=src + 1,
                passage=g.text[i],
                score=float(values[j]),
                support=float(p[j, 0]),
                contradiction=float(p[j, 1]),
            )
        )
        if len(picked) == 2:
            break
    return picked


def query(g, q, run):
    idx, w, sim = shortlist(g, [q])
    p = run([(g.text[i], q) for i in idx[0]])
    return choose(g, idx[0], w[0], sim[0], p)


def check(encoder, run):
    rows = [list(map(norm, line.split("|"))) for line in CASES]
    vec = vectors({s for row in rows for s in row}, encoder, "private/vectors.sqlite")
    for lang, part in [("en", rows[::2]), ("zh", rows[1::2])]:
        for arm in ["dense", "consensus", "rerank"]:
            hits = []
            for i, (q, *passages) in enumerate(part):
                # Restore the same permutation for each arm.
                order = np.random.default_rng(2027 + i).permutation(len(passages))
                g = EvidenceGraph([[passages[j]] for j in order], vec)
                if arm == "rerank":
                    got = [v["passage"] for v in query(g, q, run)]
                else:
                    got = [s for _, s in g.context([q], arm)[0][1]]
                hits.append(len(set(got) & set(passages[:2])))
            print(
                lang,
                arm,
                "hits",
                sum(hits),
                "of",
                len(part) * 2,
                "both",
                hits.count(2),
                "of",
                len(part),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--input", type=Path, help="Private JSON with claim and references")
    a = p.parse_args()
    run = nli(a.nli, a.device)
    if not a.input:
        check(a.encoder, run)
    else:
        data = json.loads(a.input.read_text())
        q = norm(data["claim"])
        sources = [
            (i, segments(norm(d)))
            for i, d in enumerate(data["references"], 1)
            if norm(d) and norm(d) != q
        ]
        docs = [d for i, d in sources]
        if len(docs) < 2:
            raise ValueError("Need at least two independent non-self references")
        vec = vectors(
            {q} | {s for d in docs for s in d}, a.encoder, "private/vectors.sqlite"
        )
        result = query(EvidenceGraph(docs, vec), q, run)
        for row in result:
            row["source"] = sources[row["source"] - 1][0]
        print(json.dumps(result, ensure_ascii=False))
