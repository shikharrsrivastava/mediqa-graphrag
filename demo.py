"""Fabricated language exercise only. No real answers, images or health data."""

import random
import sys
from pathlib import Path

import numpy as np

from grader import KEY, axes, write


def generate(start, n):
    rows = []
    for e in range(start, start + n):
        for lang in ("en", "zh"):
            rng = random.Random(2027 + e + (10 if lang == "zh" else 0))
            words = (
                "red square left blue circle above small triangle green star".split()
                if lang == "en"
                else list("红方块左蓝圆上小三角绿星")
            )
            join = " " if lang == "en" else ""
            rng.shuffle(words)
            refs = [join.join(words[i : i + 7]) for i in range(3)]
            candidates = [
                join.join(words[: rng.randrange(4, 8)]) + join + "!",
                join.join(words[3:7]),
                join.join(words[-3:]),
                refs[0],
                refs[1],
                refs[2],
            ]
            for m in axes(lang):
                for t, ref in enumerate(refs):
                    for j, c in enumerate(
                        candidates[
                            : 3
                            if lang == "en" and m != "disagree"
                            else (5 if start == 0 else 6)
                        ]
                    ):
                        quality = [0.8, 0.55, 0.15, 0.75, 0.6, 0.55][j] + rng.uniform(
                            -0.45, 0.45
                        )
                        value = (
                            int(quality < 0.42)
                            if m == "disagree"
                            else round(np.clip(quality, 0, 1) * 2) / 2
                        )
                        rows.append(
                            dict(
                                zip(KEY, (f"demo{e}", lang, c, f"c{j}", m, f"r{t}")),
                                reference=ref,
                                value=value,
                            )
                        )
    return rows


if __name__ == "__main__":
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=False)
    train = generate(0, 20)
    write(d / "gold.jsonl", train)
    write(d / "dev.jsonl", [dict(r, value=None) for r in train])
    write(d / "test.jsonl", [dict(r, value=None) for r in generate(100, 5)])
