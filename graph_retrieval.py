"""Per-case graph of sources, sentence assertions and clinical concepts."""

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

from conflicts import TOPICS, states
from grader import key, norm

ARMS = ("dense", "graph", "consensus")
LEX = {
    **TOPICS,
    "infection": r"infect\w*|感染",
    "eczema": r"eczema|dermatitis|湿疹|皮炎",
    "acne": r"acne|痤疮|粉刺",
    "fungal": r"fung\w*|tinea|真菌|癣",
    "allergy": r"allerg\w*|过敏",
    "scar": r"scar\w*|瘢痕|疤",
    "ulcer": r"ulcer\w*|溃疡",
    "wound": r"wound\w*|伤口|创面",
    "rash": r"rash\w*|皮疹",
    "blister": r"blister\w*|水疱|水泡",
    "diabetes": r"diabet\w*|糖尿病",
    "antibiotic": r"antibiotic\w*|抗生素",
    "steroid": r"steroid\w*|激素",
    "dressing": r"dressing\w*|bandage\w*|敷料|包扎|换药",
    "clean": r"clean\w*|wash\w*|清洗|清洁",
    "moisturize": r"moisturi\w*|保湿",
    "referral": r"dermatologist|see a doctor|hospital|就诊|就医|医院|皮肤科",
    "biopsy": r"biopsy|活检",
    "surgery": r"surger\w*|手术",
    "sun": r"sunscreen|sun protection|防晒",
}


@lru_cache(maxsize=16384)
def concepts(s):
    return frozenset(t for t, p in LEX.items() if re.search(p, s, re.I))


def sources(rows):
    grouped = defaultdict(dict)
    for row in rows:
        k = key(row)[:4]
        r = norm(row.get("reference") or "")
        if r and r != norm(k[2]):
            author = row["rater_id"]
            if grouped[k].setdefault(author, r) != r:
                raise ValueError("Conflicting source text for one rater")
    if len(grouped) != len({key(row)[:4] for row in rows}):
        raise ValueError("Missing source")
    return {
        k: tuple(sorted(v.items(), key=lambda t: str(t[0]))) for k, v in grouped.items()
    }


def soft(a):
    x = np.exp(a - a.max(axis=1, keepdims=True))
    return x / x.sum(1, keepdims=True)


class EvidenceGraph:
    def __init__(self, documents, vec):
        self.vec = vec
        self.nodes = [
            (i, s) for i, doc in enumerate(documents) for s in dict.fromkeys(doc)
        ]
        self.text = [s for i, s in self.nodes]
        self.src = np.array([i for i, s in self.nodes])
        self.matrix = np.stack([vec[s] for s in self.text])
        self.tags = [concepts(s) for s in self.text]
        self.triples = []
        n = len(self.text)
        self.n = n
        tags = sorted(set().union(*self.tags))
        size = n + len(documents) + len(tags)
        adj = np.zeros((size, size))

        def link(i, j, typ, w):
            self.triples.append((i, typ, j))
            adj[i, j] = adj[j, i] = w

        for i, (a, s) in enumerate(self.nodes):
            link(n + a, i, "authored", 0.35)
            for t in sorted(self.tags[i]):
                link(i, n + len(documents) + tags.index(t), "mentions", 1.0)
        self.entities = tags
        sims = self.matrix @ self.matrix.T
        support = [{a} for a in self.src]
        for i in range(n):
            for j in range(i):
                if self.src[i] == self.src[j]:
                    continue
                x, y = states(self.text[i]), states(self.text[j])
                conflict = any(x[t] != y[t] for t in x.keys() & y.keys())
                shared = self.tags[i] & self.tags[j]
                if conflict:
                    if shared:
                        link(i, j, "potential conflict", 0.5)
                elif sims[i, j] >= 0.91 or (shared and sims[i, j] >= 0.84):
                    link(i, j, "similar", 1.0)
                    support[i].add(self.src[j])
                    support[j].add(self.src[i])
        self.support = np.array([len(g) / len(documents) for g in support])
        self.transition = adj / np.maximum(adj.sum(1, keepdims=True), 1e-12)

    def scores(self, query, arm):
        if arm not in ARMS:
            raise ValueError("Unknown method")
        sim = np.stack([self.vec[s] for s in query]) @ self.matrix.T
        seed = soft(sim * 24)
        weights = np.ones(self.n)
        if arm != "dense":
            overlap = np.array(
                [
                    [
                        len(concepts(q) & t) / max(1, len(concepts(q) | t))
                        for t in self.tags
                    ]
                    for q in query
                ]
            )
            init = soft(sim * 24 + 1.5 * overlap)
            p = np.pad(init, ((0, 0), (0, len(self.transition) - self.n)))
            z = p
            for _ in range(12):
                z = 0.4 * p + 0.6 * z @ self.transition
            seed = z[:, : self.n]
            if arm == "consensus":
                weights += self.support
        return seed*weights,weights,sim

    def retrieve(self,query,arm):
        values,weights,sim=self.scores(query,arm)
        rank = np.argsort(-values, axis=1, kind="stable")
        selected = []
        for row in rank:
            seen = set()
            chosen = []
            for idx in row:
                if self.src[idx] not in seen:
                    chosen.append(int(idx))
                    seen.add(self.src[idx])
                if len(chosen) == 2:
                    break
            selected.append(chosen)
        return selected, weights, sim

    def context(self, query, arm):
        ids, _, _ = self.retrieve(query, arm)
        return [
            (q, [(int(self.src[i]), self.text[i]) for i in group])
            for q, group in zip(query, ids)
        ]
