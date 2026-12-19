"""Cross-fitted bilingual panel plus expert-vote ranking. No test labels."""

import json
from collections import defaultdict

import numpy as np

from evidence import uid
from experiment import evaluate
from grader import (
    SCORER,
    build,
    digest,
    folds,
    index,
    predict,
    read,
    render,
    subset,
    write,
)
from offset import shrink
from panel import fit_panel
from panel_run import RECIPE
from scoring import options
from screen import cluster


def ensemble(rows, truth, models, features, seed, rerank=False):
    ratings = defaultdict(dict)
    for k, r in index(truth, True).items():
        ratings[k[:-1]][k[-1]] = r["value"]
    x = {k: np.r_[v, features[uid(k[:4])]] for k, v in build(rows).items()}
    if x.keys() != ratings.keys() or not np.isfinite(np.stack(list(x.values()))).all():
        raise ValueError("Incomplete feature or rating coverage")
    ranked = {}
    for tr, te in folds(x, 5, seed):
        if tr & te:
            raise ValueError("Encounter overlap")
        ranked.update(
            predict(
                subset(x, tr),
                subset(ratings, tr),
                subset(x, te),
                "pair",
                80,
                0.18,
                0.05,
            )
        )
    blocks = defaultdict(list)
    for k in x:
        blocks[k[0], k[1], k[4]].append(k)
    result = {}
    for (_, lang, m), keys in blocks.items():
        name, gap = RECIPE[lang][m]
        mat = {n: np.array([[v[k] for k in keys]]) for n, v in models.items()}
        p = dict(options(mat))[name]
        # Keep the established panel scale for its tie thresholds.
        q = np.array([ranked[k] for k in keys])
        from augment import preserve

        s = cluster(0.88 * p + 0.12 * q if rerank else p, gap)[0].clip(0, 1)
        result.update(zip(keys, preserve(s, 0.22 * (q - p[0]))))
    return shrink(render(rows, result), {"en": 0.5, "zh": 0.75})


def run(encoder, arms, root, precomputed=None):
    if digest("official_scorer.py") != SCORER:
        raise ValueError("Scorer changed")
    rows = read("private/system.jsonl")
    truth = read("private/ratings.jsonl")
    if index(rows).keys() != index(truth, True).keys():
        raise ValueError("Rating mismatch")
    report = {}
    for seed in (2027, 73):
        models = None
        for arm, features in arms.items():
            dest = root / f"{arm}-{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            scores = dest / "scores.json"
            if not scores.exists():
                if models is None:
                    if precomputed:
                        models = precomputed(seed)
                    else:
                        raw = fit_panel(rows, truth, seed, encoder)
                        models = {
                            n: {
                                k: float(
                                    np.clip(
                                        0.5 + 0.2 * v if n.endswith("rel") else v, 0, 1
                                    )
                                )
                                for k, v in vals.items()
                            }
                            for n, vals in raw.items()
                        }
                result = ensemble(
                    rows, truth, models, features, seed, arm.endswith("-rank")
                )
                tmp = dest / "pending.jsonl"
                tmp.unlink(missing_ok=True)
                write(tmp, result)
                tmp.replace(dest / "prediction.jsonl")
                evaluate("official_scorer.py", "private/ratings.jsonl", dest)
            sc = json.loads(scores.read_text())
            report[dest.name] = {
                k: v
                for k, v in sc.items()
                if any(
                    k == f"ALL-{lang}-ALL-{metric}"
                    for lang in ["en", "zh"]
                    for metric in [
                        "3scoring-mean",
                        "False-mean",
                        "pairwise_accuracy",
                        "relativegroupadv-mean",
                    ]
                )
            }
            if len(report[dest.name]) != 8 or not all(
                -1 <= v <= 1 for v in report[dest.name].values()
            ):
                raise ValueError("Invalid official scores")
            print(
                dest.name,
                [
                    round(sc[f"ALL-{lang}-ALL-3scoring-mean"], 5)
                    for lang in ["en", "zh"]
                ],
                flush=True,
            )
            (root / "report.json").write_text(json.dumps(report, indent=2))
    return report
