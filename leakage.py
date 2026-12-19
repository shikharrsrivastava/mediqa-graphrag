"""Aggregate cross-encounter reuse audit, never log text, hashes or IDs."""

import re
from collections import defaultdict
from itertools import combinations

from grader import folds, norm, read


def audit(rows):
    owners = defaultdict(set)
    for r in rows:
        for field in ("candidate", "reference"):
            text = re.sub(r"[\W_]+", "", norm(r.get(field) or ""))
            if text:
                owners[r["lang"], text].add((r["encounter_id"], field))
    shared = defaultdict(set)
    for (lang, text), group in owners.items():
        for (a, i), (b, j) in combinations(group, 2):
            if a != b:
                key = lang, "/".join(sorted((i, j)))
                shared[key].add(tuple(sorted((a, b))))
    return shared


if __name__ == "__main__":
    rows = read("private/system.jsonl")
    result = audit(rows)
    print("Distinct encounter pairs with repeated normalized text")
    for key, edges in sorted(result.items()):
        print(key, len(edges))
    ids = {r["encounter_id"] for r in rows}
    for seed in [2027, 73]:
        parts = list(folds([(i,) for i in ids], 5, seed))
        seen = set()
        for tr, te in parts:
            if tr & te or te & seen or tr | te != ids:
                raise ValueError("Encounter leakage")
            seen.update(te)
        if seen != ids:
            raise ValueError("Incomplete split")
        print(seed, "held out exactly once", len(seen))
