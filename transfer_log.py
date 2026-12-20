"""Export numerical summaries only. All individual examples and outputs stay private."""

import argparse
import csv
import json
from pathlib import Path

STUDIES = [
    "combined",
    "family",
    "margin",
    "marginstrict",
    "refine",
    "refine_other",
    "tokenstrict",
    "fusion_exact",
    "fusion_other",
    "shared",
    "first",
    "firststrict",
    "expert",
    "ablate",
    "ablatestrict",
    "context",
    "contextstrict",
    "rank",
    "rankstrict",
    "reconcile",
    "reconcilestrict",
]
CHECKS = {
    "combined": ["confirmed"],
    "family": ["verified_family", "verified_family73"],
    "first": ["verified_first"],
    "margin": ["verified2"],
    "refine_other": ["verified_token"],
    "tokenstrict": ["verified_stricttoken"],
    "reconcile": ["checked_replace"],
    "reconcilestrict": ["checked_replace_strict"],
}


def export(root, dest):
    with dest.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "study",
                "split",
                "seed",
                "model",
                "language",
                "direct",
                "pair",
                "relative",
                "composite",
                "stage_s",
                "time_scope",
                "score_check",
                "screen_s",
                "scorer_s",
            ]
        )
        for study in STUDIES:
            for seed in [2027, 73]:
                fusion = study.startswith("fusion_") or study == "shared"
                path = (
                    root
                    / study
                    / (f"fusion{seed}.json" if fusion else f"metrics{seed}.json")
                )
                # The earlier, lower precision run was superseded by fusion_exact.
                if study == "shared" and not path.exists():
                    continue
                obj = json.loads(path.read_text())
                models = obj if fusion else obj["runs"]
                for n, z in models.items():
                    dt = (
                        z["seconds"]
                        if fusion
                        else obj.get("fit_sec", obj.get("solver_sec", {}).get(n))
                    )
                    scope = (
                        "fusion"
                        if fusion
                        else (
                            "solver only"
                            if study.startswith(("first", "ablate"))
                            else "shared fit across arms"
                        )
                    )
                    source = "screen"
                    official_time = ""
                    if n in ("submitted_recipe", "base"):
                        dt = None
                        scope = "precomputed"
                    for subdir in CHECKS.get(study, []):
                        check = root / subdir / f"official{seed}.json"
                        if check.exists():
                            verified = json.loads(check.read_text()).get(n)
                            if verified:
                                for l in ["en", "zh"]:
                                    if (
                                        max(
                                            abs(a - b)
                                            for a, b in zip(
                                                verified[l], z["metrics"][l]
                                            )
                                        )
                                        > 1.0e-7
                                    ):
                                        raise ValueError("screen mismatch")
                                source = "official"
                                official_time = round(verified["seconds"], 3)
                    for l in ["en", "zh"]:
                        w.writerow(
                            [
                                study,
                                "family"
                                if study == "family" or study.endswith("strict")
                                else "encounter",
                                seed,
                                n,
                                l,
                                *[f"{v:.8f}" for v in z["metrics"][l]],
                                "" if dt is None else round(dt, 3),
                                scope,
                                source,
                                round(z.get("screen_sec", 0), 3) if not fusion else "",
                                official_time,
                            ]
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    export(a.root, a.dest)
