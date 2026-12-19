"""Score all fabricated diagnostic pairs locally. The cache never receives patient input."""

import argparse
import json
from pathlib import Path

from grader import norm
from polarity_probes import DIAGNOSTIC
from quantized import judge

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run = judge(a.model)
    with a.out.open("x") as f:
        for i, line in enumerate(DIAGNOSTIC):
            q, *refs = map(norm, line.split("|"))
            pred = run([(r, q) for r in refs])
            print(json.dumps(pred.tolist()), file=f, flush=True)
            print(i + 1, flush=True)
