"""Read-only V3 extraction audit. Run from the original clinical-v3 directory."""

import json
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing

ROLES = {"symptom", "diagnosis", "treatment", "warning", "history", "other"}


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def decode(raw):
    try:
        return json.loads(
            raw.strip().removeprefix("```json").removesuffix("```").strip()
        )
    except ValueError:
        return None


def reason(text, rows):
    if rows is None:
        return "invalid JSON or null"
    if not isinstance(rows, list):
        return "non-list"
    if not rows:
        return "empty list"
    spans = []
    for row in rows:
        if not isinstance(row, list):
            return "not nested arrays"
        if len(row) != 4:
            return "wrong field count"
        if not all(isinstance(x, str) for x in row):
            return "non-string field"
        span, _, role, _ = map(norm, row)
        if not span:
            return "empty span"
        if role not in ROLES:
            return "unknown relation"
        spans.append(span)
    source = "".join(text.split())
    output = "".join("".join(spans).split())
    if source == output:
        return "accepted by V3"
    if re.sub(r"[.,;:!?。，；：！？、]", "", source) == re.sub(
        r"[.,;:!?。，；：！？、]", "", output
    ):
        return "punctuation differences only"
    if output in source:
        return "partial contiguous quote"
    return "other text mismatch"


def recover(text, rows):
    """Dry-run only. Require full text, allowing original punctuation at boundaries."""
    if not isinstance(rows, list) or not rows:
        return
    if len(rows) == 4 and all(isinstance(x, str) or x is None for x in rows):
        rows = [rows]
    text = norm(text)
    pos = 0
    result = []
    for row in rows:
        if isinstance(row, dict) and set(row) == {
            "span",
            "subject",
            "relation",
            "object",
        }:
            row = [row[k] for k in ("span", "subject", "relation", "object")]
        if not isinstance(row, list) or len(row) != 4:
            return
        if not all(isinstance(x, str) or x is None for x in row):
            return
        s, a, r, b = [norm(x or "") for x in row]
        if not s or r not in ROLES:
            return
        start = pos
        while (
            pos < len(text)
            and not text.startswith(s, pos)
            and text[pos] in " ,;:!?。，；：！？、."
        ):
            if (
                text[pos] in ".,"
                and pos
                and text[pos - 1].isdigit()
                and text[pos + 1 : pos + 2].isdigit()
            ):
                return
            pos += 1
        if not text.startswith(s, pos):
            return
        pos += len(s)
        if (
            pos < len(text)
            and text[pos - 1].isascii()
            and text[pos - 1].isalnum()
            and text[pos].isascii()
            and text[pos].isalnum()
        ):
            return
        result.append([text[start:pos], a, r, b])
    if text[pos:].strip(" ,;:!?。，；：！？、."):
        return
    result[-1][0] += text[pos:]
    if (
        "".join(v[0] for v in result) == text
        and reason(text, result) == "accepted by V3"
    ):
        return result


def audit(path="private/clinical.sqlite"):
    reasons = Counter()
    possible = Counter()
    shapes = Counter()
    with closing(sqlite3.connect("file:" + path + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        # Release the read lock between small batches during concurrent judging.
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
                key = json.loads(k)
                if key[1] != "extract":
                    continue
                text = key[-1]
                raw = json.loads(v)
                rows = decode(raw)
                status = reason(text, rows)
                reasons[status] += 1
                if isinstance(rows, list) and rows:
                    shapes[type(rows[0]).__name__] += 1
                if status == "accepted by V3":
                    continue
                if rows is None:
                    try:
                        rows = json.loads(
                            raw.strip().removeprefix("```").removesuffix("```").strip()
                        )
                    except ValueError:
                        continue
                if recover(text, rows):
                    possible[status] += 1
    return {
        "extractions": sum(reasons.values()),
        "first_validation_result": dict(reasons),
        "first_item_types": dict(shapes),
        "additional_structural_candidates_by_reason": dict(possible),
        "additional_total": sum(possible.values()),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
