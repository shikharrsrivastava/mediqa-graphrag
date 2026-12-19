import argparse
from pathlib import Path

import numpy as np

from challenge import EXTRA
from evidence import nli
from evidence_search import query
from features import vectors
from focused import choose, plan
from grader import norm
from graph_retrieval import EvidenceGraph
from retrieval_probes import CASES


def main(a):
    texts = [[norm(x) for x in line.split("|")] for line in CASES + EXTRA]
    vec = vectors(
        {s for row in texts for s in row}, a.encoder, "private/vectors.sqlite"
    )
    run = nli(a.nli)
    for label, rows in [
        ("previous", texts[: len(CASES)]),
        ("additional", texts[len(CASES) :]),
    ]:
        for lang, group in zip(["en", "zh"], [rows[::2], rows[1::2]]):
            results = []
            for i, (q, *docs) in enumerate(group):
                order = np.random.default_rng(2027 + i).permutation(len(docs))
                g = EvidenceGraph([[docs[j]] for j in order], vec)
                p = run([(s, q) for s in g.text])
                methods = [g.retrieve([q], m)[0][0] for m in ["dense", "consensus"]]
                methods.append(
                    [
                        r["source"] - 1
                        for r in query(
                            g,
                            q,
                            lambda pairs: np.stack(
                                [p[g.text.index(t)] for t, _ in pairs]
                            ),
                        )
                    ]
                )
                for dense in (True, False):
                    ids, l, sim = plan(g, [q], dense)
                    j, w = choose(ids[0], l[0], p[ids[0]])
                    methods.append(ids[0, j])
                results.append([sum(order[list(m)] < 2) for m in methods])
            hits = np.array(results)
            print(
                label,
                lang,
                "hits",
                hits.sum(0),
                "complete",
                (hits == 2).sum(0),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--nli", type=Path, default=Path("models/nli"))
    main(p.parse_args())
