"""Contextual graph traversal with explicit assertion polarity. No ratings."""

import re
from functools import lru_cache

import numpy as np

from conflicts import BODY, TOPICS, states
from features import segments
from focused import facets, match
from graph_retrieval import EvidenceGraph, soft


def clauses(text):
    return [
        c.strip()
        for s in segments(text)
        for c in re.split(
            r"\s*(?:[;；]|\bbut\b|\bwhereas\b|\bhowever,?\b|但是|然而|但(?=有|无|没有|仍|未))\s*",
            s,
        )
        if c.strip()
    ] or [text]


SITE = set(BODY) | {"face", "finger", "toe", "eye", "scalp", "neck", "trunk", "back"}
SCOPE = {"relative", "history", "hypothetical"}


@lru_cache(20000)
def signature(s):
    f = facets(s)[0]
    return f, states(s), f & set(TOPICS)


def relation(a, b):
    x, u, tx = signature(a)
    y, v, ty = signature(b)
    if (x ^ y) & SCOPE or ("past" in x) ^ ("past" in y) and "onset" not in x | y:
        return "scope"
    for group in [SITE, {"left", "right"}, {"oral", "topical"}]:
        if x & group and y & group and not x & y & group:
            return "scope"
    if tx and ty and not tx & ty:
        return "scope"
    if len(tx) == 1 and tx == ty and not (x | y) & {"hypothetical"}:
        t = next(iter(tx))
        if (x & SITE) != (y & SITE) or (x & {"left", "right"}) != (
            y & {"left", "right"}
        ):
            return "unknown"
        if (t, "presence") in u and (t, "presence") in v:
            if u[t, "presence"] != v[t, "presence"]:
                return "opposes"
            if (t, "trend") in u:
                if (t, "trend") not in v:
                    return "unknown"
                if u[t, "trend"] != v[t, "trend"]:
                    return "opposes"
            return "matches"
    return "unknown"


def correct(p, kind):
    # Keep total non-neutral mass. No ground-truth inputs or hard grade override.
    p = np.asarray(p, float)
    if kind == "opposes" and p[0] > p[1]:
        return p[::-1]
    if kind == "scope":
        return 0.25 * p
    return p


class SignedGraph(EvidenceGraph):
    def __init__(self, docs, vec):
        super().__init__(docs, vec)
        # Source and concept nodes remain. Remove spurious agreement links.
        t = self.transition.copy()
        support = [{i} for i in self.src]
        self.edges = []
        for i, k, j in self.triples:
            if k not in ("similar", "potential conflict"):
                continue
            rel = relation(self.text[i], self.text[j])
            if rel == "scope":
                t[i, j] = t[j, i] = 0
                continue
            if rel == "opposes" or k == "potential conflict":
                self.edges.append((i, "opposes", j))
            else:
                self.edges.append((i, "similar", j))
                support[i].add(self.src[j])
                support[j].add(self.src[i])
        self.support = np.array([len(s) / len(docs) for s in support])
        self.transition = t / t.sum(1, keepdims=True)

    def plan_signed(self, qs, graph=True):
        cs = np.stack([self.vec[q] for q in qs]) @ self.matrix.T
        rel = np.array([[relation(q, s) for s in self.text] for q in qs])
        extra = np.array([[match(q, s) for s in self.text] for q in qs])
        logits = (
            15.6 * cs
            + extra
            - 1.6 * (rel == "scope")
            + 0.85 * (rel == "matches")
            + 1.4 * (rel == "opposes")
        )
        if graph:
            seeds = np.pad(soft(logits), ((0, 0), (0, len(self.transition) - self.n)))
            seeds = np.vstack(
                [seeds, np.full(len(self.transition), 1 / len(self.transition))]
            )
            walk = seeds
            for _ in range(12):
                walk = 0.4 * seeds + 0.6 * walk @ self.transition
            lift = (walk[:-1, : self.n] + 1e-9) / (walk[-1, : self.n] + 1e-9)
            logits += 0.45 * np.log(lift * (1 + self.support))
        picks = []
        for i in np.unique(self.src):
            ix = np.flatnonzero(self.src == i)
            picks.append(ix[logits[:, ix].argmax(1)])
        return np.stack(picks, axis=1), logits, cs, rel


def select(ids, l, rel, prob):
    adjusted = np.stack([correct(p, rel[i]) for i, p in zip(ids, prob, strict=True)])
    score = l[ids] + 1.35 * adjusted.sum(1)
    k = np.argsort(-score, kind="stable")[:2]
    return ids[k], soft(0.65 * score[None, k])[0], adjusted[k]


def summarize(g, qs, data, lookup, graph):
    ids, l, sim, rel = data
    vals = []
    for q, row, z, r in zip(qs, ids, l, rel):
        _idx, w, p = select(row, z, r, [lookup[g.text[i], q] for i in row])
        vals.append(w @ p)
    a, b = np.array(vals).T
    cov = (
        sim.clip(0, 1)
        * np.where(rel == "scope", 0.65, np.where(rel == "opposes", 0.5, 1))
    ).max(0)
    return list(
        map(
            float,
            [
                a.mean(),
                a.min(),
                b.mean(),
                b.max(),
                np.average(cov, weights=1 + g.support if graph else None),
                cov.min(),
            ],
        )
    )
