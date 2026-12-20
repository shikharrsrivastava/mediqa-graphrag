"""Label-free case association only. Metrics never enter model training or selection."""

import argparse
import json
import time

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from features import segments, vectors
from grader import norm, read, references


def stats(S, e, r):
    # Fixed random tie-breaking removes any benefit from template order.
    perm = np.random.default_rng(123).permutation(len(r))
    order = perm[np.argsort(-S[:, perm], axis=1, kind="stable")]
    hits = np.asarray(e)[:, None] == np.asarray(r)[order]
    totals = hits.sum(1)
    assert np.min(totals) > 0
    w = 1 / np.log2(np.arange(2, 7))
    return {
        "queries": len(e),
        "pool": len(r),
        "recall5": (hits[:, :5].sum(1) / totals).mean(),
        "precision5": hits[:, :5].mean(),
        "hit1": hits[:, 0].mean(),
        "MRR": (1 / (1 + hits.argmax(1))).mean(),
        "ndcg5": ((hits[:, :5] @ w) / np.cumsum(w)[np.minimum(5, totals) - 1]).mean(),
    }


def benchmark(rows, root, db, cache=None):
    refs = references(rows)
    sentences = {s: segments(s) for k, rs in refs.items() for s in [norm(k[2]), *rs]}
    vec = vectors({p for ps in sentences.values() for p in ps}, root, db)
    result = {}
    for l in ["en", "zh"]:
        q = [(k[0], norm(k[2])) for k in refs if k[1] == l]
        rr = sorted({(k[0], s) for k, v in refs.items() if k[1] == l for s in v})
        e, c = zip(*q)
        r, d = zip(*rr)
        t = time.perf_counter()
        V = HashingVectorizer(
            n_features=2**18, analyzer="char", ngram_range=(2, 4), alternate_sign=False
        )
        sparse = (V.transform(c) @ V.transform(d).T).toarray()
        sparse_t = time.perf_counter() - t
        t = time.perf_counter()

        def mat(a):
            return [np.stack([vec[p] for p in sentences[s]]) for s in a]

        A, B = mat(c), mat(d)

        def avg(a):
            return normalize(np.stack([m.mean(0) for m in a]))

        dense = avg(A) @ avg(B).T
        dense_t = time.perf_counter() - t
        t = time.perf_counter()
        # Compute bidirectional sentence maxima in small batches.
        b = np.vstack(B)
        offset = np.cumsum([0] + [len(x) for x in B[:-1]])
        late = []
        for a in A:
            sim = a @ b.T
            m = np.maximum.reduceat(sim, offset, axis=1).mean(0)
            v = np.add.reduceat(sim.max(0), offset) / [len(x) for x in B]
            late.append((m + v) * 0.5)
        late = np.array(late)
        late_t = time.perf_counter() - t
        if cache is not None:
            from evidence import uid

            ids = [uid(k) for k in refs if k[1] == l]
            np.savez_compressed(
                cache / f"neighbors-{l}.npz",
                ids=ids,
                owners=[uid(v) for v in r],
                sparse=sparse,
                dense=dense,
                late=late,
            )
        for name, S, secs in [
            ("char", sparse, sparse_t),
            ("mean", dense, dense_t),
            ("sentence", late, late_t),
            ("hybrid", late + 0.5 * sparse, late_t + sparse_t),
        ]:
            result[l + "_" + name] = {**stats(S, e, r), "search_seconds": secs}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["system", "encoder", "db"]:
        p.add_argument(arg)
    from pathlib import Path

    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    print(json.dumps(benchmark(read(a.system), a.encoder, a.db, a.cache), indent=2))
