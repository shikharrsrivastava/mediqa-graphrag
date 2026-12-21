"""Profile exact XLM-R lengths on the locked template and stratify baseline errors."""

import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from grader import read
from phase1.data import examples, kit, manifest
from phase1.model import LENGTH, MODEL, REVISION, tokenizer
from transfer_score import unpack


def profile(root, prior, path):
    rows = read(root / "system.jsonl")
    groups, targets = examples(rows, read(root / "ratings.jsonl"))
    _, folds = manifest(rows)
    pred = unpack(read(prior), targets)
    tok = tokenizer(MODEL, REVISION)

    @lru_cache(None)
    def length(s):
        return len(tok.encode(s, add_special_tokens=False, verbose=False))

    stat = defaultdict(list)
    overhead = tok.num_special_tokens_to_add(pair=True)
    workload = []
    for g in groups:
        sizes = []
        for k, refs in zip(g.keys, g.refs, strict=True):
            cand = length(f"{k[4]} | {k[2]}")
            total = [cand + length(r) + overhead for r in refs]
            sizes.extend([min(LENGTH, t) for t in total])
            cut = sum(t > LENGTH for t in total)
            for key in (k[1], k[1] + "-" + k[4]):
                stat[key].append(
                    (len(refs), cut, abs(pred[k] - targets[k]), max(total))
                )
        workload.append(
            [
                len(sizes),
                sum(sizes),
                len(sizes) * max(sizes),
                len(sizes) * max(sizes) ** 2,
            ]
        )
    result = {}
    for key, v in stat.items():
        n, c, e, t = np.array(v).T

        def mae(mask, e=e):
            return float(e[mask].mean()) if mask.any() else None

        result[key] = {
            "pairs": int(n.sum()),
            "cut": int(c.sum()),
            "grades": len(v),
            "affected": int((c > 0).sum()),
            "all_cut": int((n == c).sum()),
            "max_tokens": int(t.max()),
            "affected_mae": mae(c > 0),
            "other_mae": mae(c == 0),
        }
    w = np.array(workload)
    result["train_2_epochs_by_fold"] = [
        (2 * w[[g.encounter in tr for g in groups]].sum(0)).tolist() for tr, te in folds
    ]
    result["eval_all"] = w.sum(0).tolist()
    path.write_text(json.dumps(result, indent=2))
    print(result["en"], result["zh"], result["eval_all"])


if __name__ == "__main__":
    profile(kit(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
