"""Apply PROTOCOL.md to full-precision dev results. Never submit or overwrite runs."""

import argparse
import json
import math
from pathlib import Path


def promote(primary, repeat, lower):
    if not all(math.isfinite(x) for x in (primary, repeat, lower)):
        raise ValueError("Nonfinite result")
    return primary >= 0.005 and repeat > 0 and lower > 0


def composite(path, lang):
    v = json.loads((path / "scores.json").read_text())[f"ALL-{lang}-ALL-3scoring-mean"]
    if not -1 <= v <= 1:
        raise ValueError("Invalid official score")
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--search",action="store_true")
    p.add_argument("--rank",action="store_true")
    a = p.parse_args()
    summary = json.loads(a.summary.read_text())
    for lang in ["en", "zh"]:
        record = summary[lang]
        if record["draws"] != 500:
            raise ValueError("Incomplete bootstrap")
        changes = []
        for seed in (2027, 73):
            a0 = composite(Path(f"runs/aug{seed}/bilingual"), lang)
            b = composite(
                Path(
                    f"runs/search{seed}" if a.search else f"runs/rank{seed}/graph" if a.rank else f"runs/graph{seed}/consensus" if a.graph else f"runs/claims{seed}"
                ),
                lang,
            )
            if seed == 2027 and (
                abs(record["a"] - a0) > 1e-6 or abs(record["b"] - b) > 1e-6
            ):
                raise ValueError("Summary does not match scorer")
            changes.append(b - a0)
        print(
            lang,
            "PASS" if promote(*changes, record["low"]) else "KEEP PREVIOUS",
            changes,
        )
