"""Keep duplicated templates in one fold in the strict evaluation."""

from grader import folds
from leakage import audit


def families(rows):
    tags = {r["encounter_id"]: r["encounter_id"] for r in rows}
    for edges in audit(rows).values():
        for a, b in edges:
            i, j = sorted([tags[a], tags[b]])
            if i != j:
                tags = {e: i if t == j else t for e, t in tags.items()}
    return tags


def splits(rows, seed, strict=False):
    lookup = (
        families(rows)
        if strict
        else {r["encounter_id"]: r["encounter_id"] for r in rows}
    )
    seen = set()
    for a, b in folds([(i,) for i in set(lookup.values())], 5, seed):
        tr = {k for k, v in lookup.items() if v in a}
        te = {k for k, v in lookup.items() if v in b}
        assert not tr & te and not seen & te and tr | te == set(lookup)
        assert not {lookup[i] for i in tr} & {lookup[i] for i in te}
        seen.update(te)
        yield tr, te
    assert seen == set(lookup)
