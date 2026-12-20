"""Build a separate, private correction overlay. No inference or source cache writes."""

import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from audit_extractions import ROLES, decode, norm, reason, recover


def repair(text, raw):
    rows = decode(raw)
    status = reason(text, rows)
    if status == "accepted by V3":
        return "original", None
    if status not in ("punctuation differences only", "unknown relation"):
        return "fallback", None
    if not all(
        isinstance(r, list) and len(r) == 4 and all(isinstance(x, str) for x in r)
        for r in rows
    ):
        return "fallback", None
    clean = []
    unknown = False
    for span, a, role, b in rows:
        if norm(role) not in ROLES:
            unknown = True
            # Retain the source words but infer no edges from unsupported relations.
            a, role, b = "", "other", ""
        clean.append([span, a, role, b])
    fixed = recover(text, clean)
    if not fixed or "".join(r[0] for r in fixed) != norm(text):
        return "fallback", None
    for r in fixed:
        for idx in (1, 3):
            if r[idx] not in r[0]:
                r[idx] = ""
    if reason(text, fixed) != "accepted by V3":
        return "fallback", None
    return ("unknown_role_removed" if unknown else "punctuation_restored"), fixed


def build(source=Path("private/clinical.sqlite"), target=Path("private/recovery-v1")):
    counts = Counter()
    fixes = {}
    version = set()
    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        last = 0
        limit = db.execute("SELECT max(rowid) FROM memo").fetchone()[0] or 0
        while last < limit:
            batch = db.execute(
                "SELECT rowid,k,value FROM memo WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT 128",
                (last, limit),
            ).fetchall()
            if not batch:
                break
            for last, k, v in batch:
                rev, mode, prompt, item = json.loads(k)
                if mode != "extract":
                    continue
                version.add((rev, prompt))
                result, rows = repair(item, json.loads(v))
                counts[result] += 1
                if rows is not None:
                    fixes[hashlib.sha256(k.encode()).hexdigest()] = rows
    if len(version) != 1:
        raise ValueError("Expected one extraction configuration")
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = json.dumps(fixes, sort_keys=True, ensure_ascii=False).encode()
    name = "overlay-" + hashlib.sha256(payload).hexdigest()[:16] + ".json"
    with tempfile.NamedTemporaryFile(dir=target, delete=False) as f:
        f.write(payload)
    os.replace(f.name, target / name)
    return {
        "segments": sum(counts.values()),
        **counts,
        "structurally_usable": counts["original"] + len(fixes),
        "overlay": name,
    }


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(build(), indent=2))
