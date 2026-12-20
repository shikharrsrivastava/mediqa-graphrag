"""Label-free features for comparisons within each supplied reference panel."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence import uid
from features import segments, vectors
from grader import lexical, norm, read, references, units, write


def summary(a):
    a = np.asarray(a)
    return np.concatenate([a.mean(0), a.max(0), a.min(0), a.std(0)])


def score_sentences(q, r):
    sim = q @ r.T
    top = sim.max(1)
    cover = sim.max(0)
    return np.array(
        [top.mean(), cover.mean(), top.min(), cover.min(), sim.mean(), sim.max()]
    )


def assemble(rows, encoder, db, nli_path, tok_path):
    t = perf_counter()
    refs = references(rows)
    tok = {h: dict(x) for h, x in read(tok_path)}
    nli = defaultdict(list)
    for h, a, b in read(nli_path):
        nli[h].append([a, b])
    # evidence.collect processes each answer's sorted references in stable length order.
    keys = list(refs)
    assert set(tok) == set(nli) == {uid(k) for k in keys}
    texts = {s for k in keys for s in [norm(k[2]), *refs[k]]}
    parts = {s: segments(s) for s in texts}
    emb = vectors({p for v in parts.values() for p in v}, encoder, db)
    vec = {s: np.stack([emb[p] for p in v]) for s, v in parts.items()}
    print("load embeddings seconds", round(perf_counter() - t, 3), flush=True)
    peers = defaultdict(list)
    for k in keys:
        peers[k[:2]].append(k)
    result = []
    for k in keys:
        c = norm(k[2])
        h = uid(k)
        rr = sorted(refs[k], key=len)
        if not len(nli[h]) == len(rr) == len(tok[h]):
            raise ValueError("Missing source")
        dense = np.stack([score_sentences(vec[c], vec[r]) for r in rr])
        late = np.array([tok[h][uid(r)] for r in rr])
        # Estimate source salience from how much the other references cover that source.
        agree = np.array(
            [
                np.mean([score_sentences(vec[r], vec[s])[0] for s in rr if s != r])
                if len(rr) > 1
                else 0
                for r in rr
            ]
        )
        w = np.exp(25 * (agree - agree.max()))
        w /= w.sum()
        others = [norm(u[2]) for u in peers[k[:2]] if k != u]
        peer = np.stack([score_sentences(vec[c], vec[s]) for s in others])
        joint = np.c_[dense, late[:, [0, 1, 6, 7]], nli[h]]
        lens = np.array([len(units(r, k[1])) for r in rr])
        style = np.array(
            [
                np.log1p(len(c)),
                len(parts[c]),
                len(units(c, k[1])) / (1 + lens.mean()),
                len(c) == 0,
                len(set(c)) / (1 + len(c)),
            ]
        )
        z = {
            "lex": lexical(k, rr),
            "style": style,
            "sent": summary(dense),
            "token": summary(late),
            "nli": summary(nli[h]),
            "cons": np.r_[
                summary(peer),
                agree.mean(),
                agree.std(),
                w @ joint - joint.mean(0),
                summary(lens[:, None]),
            ],
            "vec": vec[c].mean(0),
            "delta": vec[c].mean(0) - np.mean([vec[r].mean(0) for r in rr], axis=0),
        }
        result.append([h, {key: v.tolist() for key, v in z.items()}])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["system", "encoder", "db", "nli", "tokens", "out"]:
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    t = perf_counter()
    write(a.out, assemble(read(a.system), a.encoder, a.db, a.nli, a.tokens))
    print("feature assembly seconds", round(perf_counter() - t, 3))
