"""Optional narrow bilingual warning signals, never hard-coded grade overrides."""

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

TOPICS = {
    "pain": r"\b(?:pain|painful|discomfort|ache)\b|疼|痛",
    "fever": r"\b(?:fever|feverish|afebrile)\b|发烧|发热|体温正常",
    "bleeding": r"\b(?:bleeding|blood loss|bleeds)\b|出血|流血",
    "redness": r"\b(?:erythema|redness|red)\b|发红|红斑",
    "swelling": r"\b(?:swollen|swelling|edema)\b|水肿|肿胀|肿了",
    "drainage": r"\b(?:pus|discharge|drainage)\b|脓液|渗液|流脓",
    "itch": r"\b(?:itching|itchy|itch)\b|瘙痒|发痒",
    "numbness": r"\b(?:numb|numbness)\b|麻木",
}
BODY = {
    "hand": "hand|手部",
    "leg": "leg|小腿",
    "foot": "foot|足部",
    "arm": "arm|手臂",
    "knee": "knee|膝",
    "ankle": "ankle|脚踝|踝部",
    "wrist": "wrist|手腕",
    "elbow": "elbow|肘部",
}
UNCERTAIN = r"\b(?:if|unless|may|could|might|should|possible|history|previously|watch for|monitor|rule out)\b|如果|可能|若|曾经|注意|排除|[?？]"
NEG = r"\b(?:no|not|never|denies|without|absent|afebrile|stopped|resolved|ceased)\b|n't|无|没有|未见|否认|不再|停止|体温正常|消失"
ONGOING = (
    r"\b(?:not|never) (?:yet )?(?:stopped|resolved|ceased)\b|(?:未|没有)(?:完全)?停止"
)
UP = r"\b(?:worse|worsening|increased|increasing|intensified|worsened|spreading)\b|加重|更痛|增多|恶化|扩大"
DOWN = r"\b(?:better|improving|improved|decreased|decreasing|subsiding|less)\b|好转|缓解|减轻|减少|消退"


@lru_cache(maxsize=8192)
def states(text):
    evidence = defaultdict(set)
    for s in re.split(r"[,，;；。！!\n]|\.(?:\s|$)|\bbut\b|但是", text.casefold()):
        if re.search(UNCERTAIN, s):
            continue
        topics = [t for t, p in TOPICS.items() if re.search(p, s)]
        if len(topics) == 1:
            t = topics[0]
            up, down = bool(re.search(UP, s)), bool(re.search(DOWN, s))
            if (up or down) and re.search(NEG, s):
                continue
            if up and down:
                continue
            negative = bool(re.search(NEG, s)) and not re.search(ONGOING, s)
            evidence[t, "presence"].add(-1 if negative else 1)
            if up or down:
                evidence[t, "trend"].add(1 if up else -1)
        left, right = (
            bool(re.search(r"\bleft\b|左", s)),
            bool(re.search(r"\bright\b|右", s)),
        )
        if left != right:
            for t, pattern in BODY.items():
                if re.search(pattern, s):
                    evidence[t, "side"].add(1 if right else -1)
    return {k: next(iter(v)) for k, v in evidence.items() if len(v) == 1}


def compare(candidate, reference):
    x, y = states(candidate), states(reference)
    common = x.keys() & y.keys()
    issues = {k[1] for k in common if x[k] != y[k]}
    return [
        int(bool(common)),
        int(bool(issues)),
        *(int(m in issues) for m in ("presence", "trend", "side")),
    ]


def cues(candidate, refs):
    a = np.array([compare(candidate, r) for r in refs], float)
    return np.r_[a.mean(0), a.max(0)]
