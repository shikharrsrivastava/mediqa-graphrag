"""Export checked aggregate numbers only. Reject missing or inconsistent official runs."""

import json
import sys
from pathlib import Path

import numpy as np


def collect(folder):
    def load(name):
        return json.loads((folder / name).read_text())

    summary = {
        "columns": ["unknown direct", "pair accuracy", "relative", "composite"],
        "partitions": {},
    }
    for seed in ("2027", "73"):
        data = load("results.json")[seed]
        probes = dict(data["scores"])
        for file in ["targets", "loss", "decisions"]:
            probes.update(load(file + ".json")[seed])
        checked = {}
        for check in ["check", "controls", "targetcheck", "lcheck", "decisioncheck"]:
            for arm, result in load(check + "/official" + seed + ".json").items():
                official = {l: result[l] for l in ("en", "zh")}
                if checked.setdefault(arm, official) != official:
                    raise ValueError("conflicting scores")
                for lang, v in official.items():
                    np.testing.assert_allclose(v, probes[arm][lang], atol=1e-8, rtol=0)
        if len(checked) != 17 or checked.keys() != probes.keys():
            raise ValueError("incomplete scoring")
        summary["partitions"][seed] = {
            "official": checked,
            "dimension_scores": {
                n: {k: v for k, v in z.items() if "-" in k} for n, z in probes.items()
            },
            "diagnostics": data["diagnostics"],
        }
    summary["lengths"] = load("budget.json")
    summary["paired"] = {
        **{k.split(":", 1)[1]: v for k, v in load("stats.json").items()},
        **load("other.json"),
    }
    return summary


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "summary.json").write_text(
        json.dumps(collect(folder), indent=2, allow_nan=False) + "\n"
    )
