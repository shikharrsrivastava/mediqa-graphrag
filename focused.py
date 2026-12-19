"""Source-stratified graph retrieval. No ratings, case IDs or author IDs as features."""

import re
from functools import lru_cache

import numpy as np

from conflicts import BODY
from graph_retrieval import concepts, soft

PATTERNS = {
    **BODY,
    "foot": r"feet|foot|足|脚(?!踝)",
    "scalp": r"scalp|头皮",
    "trunk": r"trunk|torso|躯干",
    "face": r"facial|face|面部|脸",
    "eye": r"eyes?|眼",
    "neck": r"neck|颈",
    "back": r"back|背",
    "finger": r"finger|手指",
    "toe": r"toe|脚趾",
    "mouth": r"mouth|唇|口腔",
    "left": r"\bleft\b|左",
    "right": r"\bright\b|右",
    "oral": r"oral|by mouth|tablets?|capsules?|口服|药片|胶囊",
    "topical": r"cream|ointment|topical|涂|外用|软膏",
    "trend": r"wors|improv|increas|decreas|less|more|fad|subsid|grow|加重|消退|加剧|好转|减|缓解|变浅|增|越来越",
    "onset": r"\b(?:start|began|begin|onset|first appear)|开始|首次|初发|出现于",
    "spread": r"spread|extend|confined|扩散|蔓延|局限|只在",
    "procedure": r"biops|skin sample|活检|皮肤样本",
    "fever": r"temperature|体温",
    "rash": r"eruption|lesion|皮损",
    "antibiotic": r"抗菌药",
    "drainage": r"purulen|脓性",
    "itch": r"itch|痒",
    "blister": r"vesicl|疱",
    "swelling": r"oedema|肿",
    "history": r"history|prior|previous|ever had|既往|过去|从未|以往",
    "relative": r"parent|relative|mother|father|sister|brother|家长|家人|母亲|父亲",
    "hypothetical": r"\b(if|may|might|could|consider|watch|discuss|monitor|check whether|possible|should|unless)|如果|若|可能|考虑|讨论|注意|观察|建议|是否|[?？]",
    "past": r"last (?:year|month|week)|yesterday|ago|去年|昨天|前天|周前|月前",
    "current": r"currently|at present|today|now|当前|今天|现在|目前",
}


@lru_cache(24000)
def facets(s):
    tags = set(concepts(s)) | {t for t, r in PATTERNS.items() if re.search(r, s)}
    tags.update(re.findall(r"\d+(?:\.\d+)?", s))
    tokens = re.findall(r"[a-z]{3,}|[\u3400-\u9fff]", s)
    return tags, set(tokens) - set(
        "the has and with there for from are have patient this that was".split()
    )


def match(a, b):
    x, u = facets(a)
    y, v = facets(b)
    sim = len(u & v) / max(1, len(u | v))
    drop = {"relative", "hypothetical", "past", "current"}
    f = x - drop
    h = y - drop
    overlap = (len(f & h) - 0.35 * len(f - h)) / max(1, len(f | h))
    mismatch = sum((k in x) != (k in y) for k in ["relative", "hypothetical"])
    mismatch += int("current" in x and "past" in y and "onset" not in x)
    return 1.6 * overlap + 0.65 * sim - 1.65 * mismatch


def plan(g, qs, dense=False):
    pr, _, sim = g.scores(qs, "dense" if dense else "consensus")
    logits = 24 * sim
    if not dense:
        context = np.array([[match(q, s) for s in g.text] for q in qs])
        # Divide out query-independent centrality to limit generic hubs.
        z = np.ones(len(g.transition)) / len(g.transition)
        for _ in range(12):
            z = 0.4 / len(z) + 0.6 * z @ g.transition
        lift = np.log((pr + 1e-9) / (z[: g.n] + 1e-9))
        logits = 0.65 * logits + 0.55 * lift + context
    rows = []
    for row in logits:
        rows.append(
            [
                int(k[np.argmax(row[k])])
                for k in (np.flatnonzero(g.src == i) for i in np.unique(g.src))
            ]
        )
    return np.array(rows), logits, sim


def choose(idx, l, p):
    if not np.isfinite(p).all():
        raise ValueError("Invalid NLI")
    score = l[idx] + 1.35 * p.sum(1)
    selected = np.argsort(-score, kind="stable")[:2]
    return selected, soft(score[selected][None, :] * 0.65)[0]


def summarize(g, qs, data, lookup, dense=False):
    ids, l, sim = data
    vals = []
    for s, row, logits in zip(qs, ids, l):
        p = np.stack([lookup[g.text[i], s] for i in row])
        sel, w = choose(row, logits, p)
        vals.append(w @ p[sel])
    a, b = np.stack(vals).T
    cov = sim.max(0).clip(0, 1)
    return [
        float(t)
        for t in [
            a.mean(),
            a.min(),
            b.mean(),
            b.max(),
            np.average(cov, weights=np.ones(g.n) if dense else 1 + g.support),
            cov.min(),
        ]
    ]
