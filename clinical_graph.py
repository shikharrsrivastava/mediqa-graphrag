"""In-memory source, clause, entity and relation graph. No gold data access."""

import json
import re

import numpy as np

from grader import norm, units
from graph_retrieval import concepts, soft
from signed_graph import clauses, relation

ROLES = {"symptom", "diagnosis", "treatment", "warning", "history", "other"}


def parse(text, raw):
    # Keep exact spans only. Fall back on any loss of context or invented text.
    try:
        rows = json.loads(
            raw.strip().removeprefix("```json").removesuffix("```").strip()
        )
        if not isinstance(rows, list) or not rows:
            raise ValueError
        out = []
        for r in rows:
            if (
                not isinstance(r, list)
                or len(r) != 4
                or not all(isinstance(s, str) for s in r)
            ):
                raise ValueError
            span, sub, pred, obj = map(norm, r)
            if not span or pred not in ROLES:
                raise ValueError
            out.append(
                (span, sub if sub in span else "", pred, obj if obj in span else "")
            )
        compact = lambda s: re.sub(r"\s+", "", s)
        if compact(text) != compact("".join(r[0] for r in out)):
            raise ValueError
        return out, True
    except (ValueError, TypeError, AttributeError):
        return [(s, "", "other", "") for s in clauses(text)], False


def tags(row):
    span, a, p, b = row
    return (
        {("concept", c) for c in concepts(span)}
        | {("entity", c) for c in [a, b] if c}
        | ({("role", p)} if p != "other" else set())
    )


def dice(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def plan(qs, docs, vec, lang):
    src = np.array([i for i, d in enumerate(docs) for _ in d])
    rows = [r for d in docs for r in d]
    text = [r[0] for r in rows]
    qtext = [r[0] for r in qs]
    sim = np.stack([vec[q] for q in qtext]) @ np.stack([vec[s] for s in text]).T
    nodes = [tags(r) | {("source", int(i))} for r, i in zip(rows, src)]
    ids = {v: i for i, v in enumerate(sorted(set.union(*nodes)))}
    n = len(rows)
    adj = np.eye(n + len(ids))
    for i, tt in enumerate(nodes):
        for node in tt:
            j = n + ids[node]
            adj[i, j] = adj[j, i] = 0.25 if node[0] == "role" else 1
    # Directed subject -> typed relation -> object paths also join passages.
    for _, a, p, b in rows:
        if a and b and p != "other":
            x, y, z = [n + ids[t] for t in (("entity", a), ("role", p), ("entity", b))]
            adj[x, y] += 0.35
            adj[y, z] += 0.35
    trans = adj / adj.sum(1, keepdims=True)
    toks = {s: set(units(s, lang)) for s in text + qtext}
    logits = 14 * sim + np.array(
        [
            [
                2 * dice(toks[q[0]], toks[r[0]])
                + 1.5 * dice(tags(q), tags(r))
                - 2 * (relation(q[0], r[0]) == "scope")
                for r in rows
            ]
            for q in qs
        ]
    )
    seed = np.pad(soft(logits), ((0, 0), (0, len(ids))))
    seed = np.vstack([seed, np.full(len(adj), 1 / len(adj))])
    mass = seed
    for _ in range(12):
        mass = 0.35 * seed + 0.65 * mass @ trans
    graph = logits + 0.85 * np.log((mass[:-1, :n] + 1e-10) / (mass[-1, :n] + 1e-10))

    def pick(scores):
        return [
            (
                q,
                [
                    (text[i], int(src[i]), float(z[i]))
                    for i in [
                        ix[z[ix].argmax()]
                        for ix in (np.flatnonzero(src == s) for s in range(len(docs)))
                    ]
                ],
            )
            for q, z in zip(qtext, scores)
        ]

    return {"flat": pick(logits), "graph": pick(graph)}, sim.max(0), src


def summarize(plan, coverage, src, cache):
    votes = []
    for q, block in plan:
        p = np.array([cache[(s, q)] for s, _, _ in block])
        if (
            p.shape != (len(block), 2)
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.sum(1).max() > 1.0001
        ):
            raise ValueError("Invalid judge")
        score = np.array([v for _, _, v in block]) + 1.8 * p.sum(1)
        i = np.argsort(-score, kind="stable")[:2]
        w = soft(score[None, i] * 0.65)[0]
        votes.append(np.r_[w @ p[i], p.mean(0), p.std(0), p.max(0)])
    x = np.stack(votes)
    cov = np.array([coverage[src == j].mean() for j in np.unique(src)])
    return np.r_[
        x.mean(0), x[:, 0].min(), x[:, 1].max(), cov.mean(), cov.min(), cov.std()
    ].tolist()
