"""Shared, case-aware model for direct ratings, pair preferences and relative scores."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grader import axes, vote

STRATA = [(lang, axis) for lang in ("en", "zh") for axis in axes(lang)]


class Cases:
    """Pack complete encounter-language-axis blocks. IDs are grouping keys only."""

    def __init__(self, features):
        self.keys = sorted(features, key=lambda k: tuple(map(str, k)))
        self.x = torch.tensor(
            np.stack([features[k] for k in self.keys]), dtype=torch.float32
        )
        if not torch.isfinite(self.x).all():
            raise ValueError("Nonfinite features")
        self.axis = torch.tensor([STRATA.index((k[1], k[4])) for k in self.keys])
        blocks = defaultdict(list)
        for i, k in enumerate(self.keys):
            blocks[k[0], k[1], k[4]].append(i)
        self.groups = list(blocks.values())
        mapping = np.zeros(len(features), int)
        for g, idx in enumerate(self.groups):
            mapping[idx] = g
        self.group = torch.from_numpy(mapping)
        self.n = torch.bincount(self.group).float()
        pairs = [p for indices in self.groups for p in combinations(indices, 2)]
        self.left, self.right = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T

    def mean(self, x):
        return torch.zeros(len(self.groups)).index_add_(0, self.group, x) / self.n

    def relative(self, score):
        centered = score - self.mean(score)[self.group]
        # Smooth when predictions are almost constant, including all-tie panels.
        return centered / torch.sqrt(self.mean(centered.square())[self.group] + 1e-4)

    def targets(self, labels):
        raters = [labels[k] for k in self.keys]
        hist = np.zeros((len(raters), 3))
        rel = np.zeros(len(raters))
        for i, ratings in enumerate(raters):
            for v in ratings.values():
                hist[i, int(v * 2)] += 1 / len(ratings)
        for indices in self.groups:
            by_rater = defaultdict(dict)
            for i in indices:
                for r, v in raters[i].items():
                    by_rater[r][i] = v
            for rv in by_rater.values():
                a = np.array(list(rv.values()), float)
                z = (a - a.mean()) / (a.std() or 1.0)
                for i, adv in zip(rv, z):
                    rel[i] += adv / len(raters[i])
        prefs = [vote(raters[i], raters[j]) + 1 for i, j in zip(self.left, self.right)]
        return (
            torch.tensor(hist, dtype=torch.float32),
            torch.tensor(rel, dtype=torch.float32),
            torch.tensor(prefs, dtype=torch.long),
        )


class Judge(nn.Module):
    """Preferences reverse exactly when the two candidates are exchanged."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.stem = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Dropout(0.1))
        self.offset = nn.Embedding(len(STRATA), 3)
        self.head = nn.Linear(24, len(STRATA) * 3, bias=False)
        self.tie = nn.Linear(24, 1)
        self.tie_prior = nn.Embedding(len(STRATA), 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.tie_prior.weight)

    def forward(self, b):
        h = self.stem(((b.x - self.mu) / self.sd).clamp(-5, 5))
        raw = self.head(h).view(len(h), len(STRATA), 3)[torch.arange(len(h)), b.axis]
        prob = (raw + self.offset(b.axis)).softmax(-1)
        score = prob[:, 2] + 0.5 * prob[:, 1]
        i, j = b.left, b.right
        diff = 5 * (score[i] - score[j])
        tie = (
            self.tie((h[i] - h[j]).abs()).flatten()
            + self.tie_prior(b.axis[i]).flatten()
        )
        return score, prob, torch.stack((-diff, tie, diff), dim=1)


def fit(features, labels, seed=2027, epochs=70, pair_weight=0.35, relative_weight=0.15):
    """Only the fold's training rows enter this function."""
    torch.manual_seed(seed)
    b = Cases(features)
    hist, target, pref = b.targets(labels)
    if not len(pref):
        raise ValueError("No pair targets")
    model = Judge(b.x.shape[1])
    model.mu.copy_(b.x.mean(0))
    model.sd.copy_(b.x.std(0, unbiased=False).clamp_min(1e-5))
    optim = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.04)
    # Equalize axis contributions within language for both correlation surrogates.
    count = torch.bincount(b.axis, minlength=len(STRATA))
    if count.min() == 0:
        raise ValueError("Training split lacks a required language or metric")
    weights = 1.0 / (count[b.axis] * torch.tensor([len(axes(k[1])) for k in b.keys]))
    weights /= weights.sum()
    pair_lang = (b.axis[b.left] >= len(axes("en"))).long()
    pair_weights = 1.0 / torch.bincount(pair_lang)[pair_lang]
    pair_weights /= pair_weights.sum()
    for _ in range(epochs):
        score, prob, logits = model(b)
        direct = -(hist * prob.clamp_min(1e-8).log()).sum(1)
        relative = (b.relative(score) - target).square()
        pair = F.cross_entropy(logits, pref, reduction="none")
        loss = weights @ (direct + relative_weight * relative) + pair_weight * (
            pair_weights @ pair
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optim.step()
    return model.eval()


def decode(values, gain, penalty=2.0, margin=0.05):
    """Maximize tie benefit minus a squared distortion cost over ordered partitions.

    The i,j gain is P(tie) minus P(correct directional prediction). A single
    ordered partition gives transitive, exactly equal scores within each tier.
    """
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all() or not np.isfinite(gain).all():
        raise ValueError("Nonfinite decoder input")
    n = len(v)
    order = np.argsort(v, kind="stable")
    best = np.full(n + 1, -np.inf)
    start = np.zeros(n + 1, dtype=int)
    best[0] = 0.0
    for stop in range(1, n + 1):
        if stop < n and v[order[stop - 1]] == v[order[stop]]:
            continue
        for a in range(stop - 1, -1, -1):
            idx = order[a:stop]
            terms = sum(gain[i, j] - margin for i, j in combinations(idx, 2))
            objective = (
                best[a] + terms - penalty * np.sum((v[idx] - v[idx].mean()) ** 2)
            )
            if objective > best[stop]:
                best[stop], start[stop] = objective, a
    result = np.empty(n)
    while n:
        a = start[n]
        idx = order[a:n]
        result[idx] = v[idx].mean()
        n = a
    return result


@torch.inference_mode()
def infer(model, features, margin=0.05, penalty=2.0):
    b = Cases(features)
    score, _, logits = model(b)
    raw = score.numpy().astype(float)
    result = raw.copy()
    if margin is not None:
        probs = logits.softmax(1).numpy()
        gains = probs[:, 1] - np.maximum(probs[:, 0], probs[:, 2])
        offset = 0
        for block in b.groups:
            n = len(block)
            matrix = np.zeros((n, n))
            for i, j in combinations(range(n), 2):
                matrix[i, j] = matrix[j, i] = gains[offset]
                offset += 1
            # Disallow tying widely separated point scores, even under a high tie prior.
            point = raw[block]
            matrix[np.abs(point[:, None] - point[None, :]) > 0.095] = -float(n * n)
            result[block] = decode(point, matrix, penalty, margin)
        # If an entire axis collapses, retain the original point scores for it.
        for axis in range(len(STRATA)):
            groups = [g for g in b.groups if b.axis[g[0]].item() == axis]
            if groups and all(np.ptp(result[g]) == 0 for g in groups):
                for g in groups:
                    result[g] = raw[g]
    return dict(zip(b.keys, result)), dict(zip(b.keys, raw))
