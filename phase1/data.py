"""Pinned validation kit, original strict folds, and inference-safe model inputs."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from grader import SCORER, digest, index
from transfer_folds import families, splits

FILES = {
    "system.jsonl": (
        "woundcare-ratingsnrubrics-valid-system.jsonl",
        "3d419e1fc3ddb1c526793b5db01e48a07592560c266a736c9dbf7a07a36a2f47",
    ),
    "ratings.jsonl": (
        "woundcare-ratingsnrubrics-valid-reference.jsonl",
        "7980b1b7adbed6d1d7ff11378e12c22f4ecd9d52c841e9a51eede40c237f569b",
    ),
    "official_scorer.py": ("code/mediqa_multirefeval_script.py", SCORER),
}
LOCK = "a2e70d25c97519f42b796e6371015c9e7fdb818a0013908b8cba466401d80ea8"
SEED = 2027


def kit(path):
    path = Path(path)
    if path.is_file():
        dest = Path("private/phase1/kit")
        dest.mkdir(parents=True, exist_ok=True)
        with ZipFile(path) as z:
            for dst, (src, expected) in FILES.items():
                raw = z.read(src)
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("wrong starter kit")
                if not (dest / dst).exists():
                    (dest / dst).write_bytes(raw)
        path = dest
    if not path.is_dir():
        raise FileNotFoundError(
            f"Place the approved development ZIP at {path} or pass --kit /path/to/kit.zip"
        )
    for name, (_, expected) in FILES.items():
        if digest(path / name) != expected:
            raise ValueError("Expected pinned development file " + name)
    return path


def manifest(rows):
    # Repeated metric/rater rows carry no new edges in the connectivity audit.
    distinct = {
        (r["encounter_id"], r["lang"], r["candidate"], r["reference"]): r for r in rows
    }
    rows = list(distinct.values())
    lookup = families(rows)
    cv = list(splits(rows, SEED, True))
    assigned = {}
    for fold, (tr, te) in enumerate(cv):
        if set(assigned) & te or tr & te or tr | te != set(lookup):
            raise ValueError("encounter split")
        if {lookup[k] for k in tr} & {lookup[k] for k in te}:
            raise ValueError("text overlap")
        assigned.update({k: fold for k in te})
    if len(assigned) != 105 or len(set(lookup.values())) != 91:
        raise ValueError("unexpected groups")
    items = sorted((e, lookup[e], assigned[e]) for e in assigned)
    signature = hashlib.sha256(
        json.dumps(items, separators=(",", ":")).encode()
    ).hexdigest()
    if signature != LOCK:
        raise ValueError("unexpected split " + signature)
    return lookup, cv


@dataclass(frozen=True)
class Group:
    keys: tuple
    refs: tuple

    @property
    def encounter(self):
        return self.keys[0][0]


def examples(rows, truth):
    source = index(rows)
    gold = index(truth, True)
    if source.keys() != gold.keys():
        raise ValueError("gold coverage")
    refs = defaultdict(dict)
    target = defaultdict(list)
    bygroup = defaultdict(set)
    for k, row in source.items():
        e, l, _c, _, m, r = k
        ref = row["reference"]
        if not ref or ref != gold[k]["reference"]:
            raise ValueError("inconsistent reference")
        bygroup[e, l, m].add(k[:-1])
        refs[k[:-1]][r] = ref
        target[k[:-1]].append(gold[k]["value"])
    groups = []
    for (_, l, m), keys in sorted(bygroup.items()):
        keys = tuple(sorted(keys))
        expected = 4 if l == "en" else 5
        if any(len(refs[k]) != expected for k in keys):
            raise ValueError("incomplete panel")
        if len(keys) != (3 if l == "en" and m != "disagree" else 5):
            raise ValueError("candidate count")
        groups.append(Group(keys, tuple(tuple(sorted(refs[k].values())) for k in keys)))
    if len(source) != 19005 or len(groups) != 945:
        raise ValueError("template size")
    return groups, {k: sum(y) / len(y) for k, y in target.items()}
