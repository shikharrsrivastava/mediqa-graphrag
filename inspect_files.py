"""Local JSONL preflight. No dependencies, network or row values in the report."""

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

KEY = ("encounter_id", "lang", "candidate", "candidate_author_id", "metric", "rater_id")
SAFE = set(KEY) | {
    "reference",
    "value",
    "rubric",
    "problem_complexity",
    "question",
    "image",
    "images",
}
AXES = {"disagree", "factualaccuracy", "completeness", "overall", "relevance"}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def scan(path):
    stats = defaultdict(Counter)
    keys = set()
    unknown = set()
    duplicates = bad = total = malformed = 0
    languages = Counter()
    coverage = defaultdict(set)
    encounters = defaultdict(set)
    metrics = Counter()
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            try:
                r = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            if not isinstance(r, dict):
                malformed += 1
                continue
            for name, v in r.items():
                if name in SAFE:
                    stats[name][type(v).__name__] += 1
                else:
                    unknown.add(name)
            k = tuple(r.get(i) for i in KEY)
            if any(
                type(x) not in (str, int) or (i != 2 and not str(x).strip())
                for i, x in enumerate(k)
            ) or not isinstance(k[2], str):
                bad += 1
                continue
            if k in keys:
                duplicates += 1
            keys.add(k)
            l = k[1] if k[1] in ("en", "zh") else "other"
            languages[l] += 1
            encounters[l].add(k[0])
            m = k[4] if k[4] in AXES else "other"
            metrics[l + "-" + m] += 1
            ref = r.get("reference")
            available = coverage[k[:4]]
            if (
                isinstance(ref, str)
                and normalized(ref)
                and normalized(ref) != normalized(k[2])
            ):
                available.add(normalized(ref))
    return {
        "rows": total,
        "invalid_json_objects": malformed,
        "missing_or_invalid_keys": bad,
        "duplicate_keys": duplicates,
        "field_types": dict(stats),
        "other_field_count": len(unknown),
        "language_rows": dict(languages),
        "metric_rows": dict(metrics),
        "shared_encounter_count": len(encounters["en"] & encounters["zh"]),
        "candidates_without_independent_references": sum(
            not v for v in coverage.values()
        ),
    }, keys


def report(dev, gold):
    d, dkeys = scan(dev)
    g, gkeys = scan(gold)
    return {
        "system": d,
        "ratings": g,
        "system_only_keys": len(dkeys - gkeys),
        "ratings_only_keys": len(gkeys - dkeys),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system")
    p.add_argument("ratings")
    a = p.parse_args()
    try:
        print(json.dumps(report(a.system, a.ratings), indent=2, sort_keys=True))
    except (OSError, UnicodeError):
        raise SystemExit(
            "Cannot read both files as UTF-8. Check format and local paths."
        )
