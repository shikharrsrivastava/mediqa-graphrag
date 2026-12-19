"""Generate a self-contained walkthrough using fabricated examples exclusively."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence import nli
from evidence_search import query
from features import vectors
from grader import norm
from graph_retrieval import EvidenceGraph
from retrieval_probes import CASES


def build(encoder, root):
    rows = [list(map(norm, line.split("|"))) for line in CASES]
    vec = vectors({s for row in rows for s in row}, encoder, "private/vectors.sqlite")
    run = nli(root)
    output = []
    for i, (q, *passages) in enumerate(rows):
        order = np.random.default_rng(2027 + i // 2).permutation(len(passages))
        g = EvidenceGraph([[passages[j]] for j in order], vec)
        methods = {}
        for m in ["dense", "consensus"]:
            methods[m] = [int(ix) for ix in g.retrieve([q], m)[0][0]]
        r = query(g, q, run)
        methods["rerank"] = [x["source"] - 1 for x in r]
        output.append(
            dict(
                q=q,
                docs=g.text,
                correct=[int(j) for j in np.where(order < 2)[0]],
                tags=[sorted(s) for s in g.tags],
                methods=methods,
                links=[
                    [int(x), t, int(y)]
                    for x, t, y in g.triples
                    if t in ["similar", "potential conflict"]
                ],
                details=r,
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
    for m in ("dense", "consensus", "rerank"):
        print(
            m,
            [
                sum(len(set(x["correct"]) & set(x["methods"][m])) for x in data[i::2])
                for i in (0, 1)
            ],
            flush=True,
        )
    with a.out.open("x") as f:
        f.write(
            Path("walkthrough.html")
            .read_text()
            .replace(
                "__CASES__",
                json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"),
            )
        )
