"""Write one private ZIP for a specific phase. Never uploads or modifies source data."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from grader import digest, read
from select_runs import select


def bundle(template, english, chinese, output, phase):
    rows = select(template, english, chinese)
    expected = {"valid": (5880, 13125, 105), "test": (5580, 13950, 93)}[phase]
    for lang, n in zip(("en", "zh"), expected):
        langrows = [r for r in rows if r["lang"] == lang]
        if (
            len(langrows) != n
            or len({r["encounter_id"] for r in langrows}) != expected[2]
        ):
            raise ValueError("Phase or row count mismatch")
    data = "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
    ).encode()
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("prediction.jsonl", data)
    with ZipFile(output) as z:
        if z.namelist() != ["prediction.jsonl"] or z.read("prediction.jsonl") != data:
            raise ValueError("Archive integrity failure")
    print("Checked", len(rows), "rows. SHA256", digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["valid", "test"])
    p.add_argument("template")
    p.add_argument("english")
    p.add_argument("chinese")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    bundle(read(a.template), read(a.english), read(a.chinese), a.output, a.phase)
