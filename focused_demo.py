"""Fabricated evidence replay and matched context ablation."""

import argparse
import json
from pathlib import Path

import numpy as np

from challenge import EXTRA
from evidence import nli
from evidence_search import query
from features import vectors
from focused import choose, match, plan
from grader import norm
from graph_retrieval import EvidenceGraph
from retrieval_probes import CASES


def build(encoder, nli_root):
    texts = [[norm(x) for x in line.split("|")] for line in CASES + EXTRA]
    vec = vectors({s for row in texts for s in row}, encoder, "private/vectors.sqlite")
    run = nli(nli_root)
    output = []
    for i, (q, *docs) in enumerate(texts):
        order = np.random.default_rng(2027 + (i // 2) % 12).permutation(len(docs))
        g = EvidenceGraph([[docs[j]] for j in order], vec)
        p = run([(s, q) for s in g.text])
        methods = {m: g.retrieve([q], m)[0][0] for m in ["dense", "consensus"]}
        methods["rerank"] = [
            r["source"] - 1
            for r in query(
                g, q, lambda pairs: np.stack([p[g.text.index(t)] for t, _ in pairs])
            )
        ]
        ids, l, sim = plan(g, [q])
        extra = np.array([match(q, t) for t in g.text])
        for m, z in [
            ("context", 0.65 * 24 * sim[0] + extra),
            ("graph", l[0] - extra),
            ("focus", l[0]),
        ]:
            sel, _ = choose(ids[0], z, p[ids[0]])
            methods[m] = ids[0, sel].tolist()
        output.append(
            dict(
                q=q,
                docs=g.text,
                correct=np.where(order < 2)[0].tolist(),
                tags=[sorted(s) for s in g.tags],
                methods=methods,
                links=[
                    [x, t, y]
                    for x, t, y in g.triples
                    if t in ("similar", "potential conflict")
                ],
                details=[
                    dict(
                        source=j + 1,
                        support=float(a),
                        contradiction=float(b),
                        cos=float(sim[0, j]),
                        context=float(extra[j]),
                    )
                    for j, (a, b) in enumerate(p)
                ],
            )
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = build(a.encoder, a.nli)
    for name, part in [("prior", data[:24]), ("additional", data[24:])]:
        for m in data[0]["methods"]:
            hits = [len(set(x["correct"]) & set(x["methods"][m])) for x in part]
            print(name, m, sum(hits[::2]), sum(hits[1::2]), "both", hits.count(2))
    with a.out.open("x") as f:
        f.write(
            Path("focused.html")
            .read_text()
            .replace(
                "__CASES__",
                json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"),
            )
        )
