"""Development-only driver. Sends no records over the network."""

import argparse
import gc
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from clinical_graph import parse, plan, summarize
from clinical_score import run
from evidence import uid
from features import segments, vectors
from grader import norm, read
from graph_retrieval import sources
from mac_guard import Guard

FILES = {
    "system": (
        "system",
        "3d419e1fc3ddb1c526793b5db01e48a07592560c266a736c9dbf7a07a36a2f47",
    ),
    "ratings": (
        "reference",
        "7980b1b7adbed6d1d7ff11378e12c22f4ecd9d52c841e9a51eede40c237f569b",
    ),
}


def setup(folder):
    Path("private").mkdir(exist_ok=True)
    for key, (name, h) in FILES.items():
        out = Path("private") / (key + ".jsonl")
        member = "woundcare-ratingsnrubrics-valid-" + name + ".jsonl"
        if not out.exists():
            for src in sorted(folder.glob("*startingki*/" + member)):
                if sha256(src.read_bytes()).hexdigest() == h:
                    out.write_bytes(src.read_bytes())
                    break
        if not out.exists():
            for z in sorted(folder.glob("*startingki*.zip")):
                with ZipFile(z) as f:
                    if member not in f.namelist():
                        continue
                    content = f.read(member)
                    if sha256(content).hexdigest() == h:
                        out.write_bytes(content)
                        break
        if not out.exists() or sha256(out.read_bytes()).hexdigest() != h:
            raise ValueError(
                "Keep the original MEDIQA development startingkit ZIP in Downloads. Expected "
                + member
            )


def call(py, mode, items):
    Path("private/tasks.json").write_text(json.dumps(items, ensure_ascii=False))
    subprocess.run([str(py), "clinical_mlx.py", mode], check=True)
    return dict(
        zip(items, json.loads(Path("private/answers.json").read_text()), strict=True)
    )


def prepare(rows, extract, embed, judge):
    groups = sources(rows)
    texts = {
        s
        for k, docs in groups.items()
        for t in [norm(k[2])] + [r for _, r in docs]
        for s in segments(t)
    }
    answer = extract(sorted(texts))
    parts = {s: parse(s, answer[s]) for s in texts}
    valid = sum(ok for _, ok in parts.values())
    print("Validated extractions", valid, "of", len(parts), flush=True)

    def expand(t):
        return [r for s in segments(t) for r in parts[s][0]]

    vec = embed({r[0] for v, _ in parts.values() for r in v})
    plans = {}
    pairs = set()
    for k, docs in groups.items():
        plans[k] = plan(expand(norm(k[2])), [expand(r) for _, r in docs], vec, k[1])
        for paths in plans[k][0].values():
            pairs.update((s, q) for q, block in paths for s, _, _ in block)
    print("Distinct pairs", len(pairs), flush=True)
    cache = judge(sorted(pairs))
    arms = {
        name: {
            uid(k): summarize(paths[name], cov, src, cache)
            for k, (paths, cov, src) in plans.items()
        }
        for name in ("graph", "flat")
    }
    return arms, {
        "validated": valid,
        "segments": len(parts),
        "pairs": len(pairs),
        "candidates": len(groups),
    }


def paired(root):
    summary = root / "paired.json"
    if not summary.exists():
        tmp = root / "pending-paired.json"
        tmp.unlink(missing_ok=True)
        with (root / "paired.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "compare.py",
                    "private/ratings.jsonl",
                    str(root / "flat-2027"),
                    str(root / "graph-2027"),
                    "--scorer",
                    "official_scorer.py",
                    "--draws",
                    "500",
                    "--summary",
                    str(tmp),
                    "--sensitivity-template",
                    "private/system.jsonl",
                ],
                check=True,
                stdout=log,
            )
        tmp.replace(summary)
    return json.loads(summary.read_text())


def main(a):
    setup(a.downloads)
    rows = read("private/system.jsonl")
    root = Path("private") / ("v3-" + a.encoder)
    root.mkdir(exist_ok=True)
    path = root / "features.json"
    if not path.exists():

        def embed(texts):
            if a.encoder == "bge":
                from clinical_bge import encode

                return encode(texts, Guard())
            return vectors(
                texts, a.e5, "private/vectors.sqlite", device="mps", guard=Guard()
            )

        def judge(pairs):
            import torch

            gc.collect()
            torch.mps.empty_cache()
            return call(a.mlx, "judge", pairs)

        arms, stats = prepare(
            rows, lambda items: call(a.mlx, "extract", items), embed, judge
        )
        tmp = root / "pending.json"
        tmp.write_text(json.dumps([arms, stats], allow_nan=False))
        tmp.replace(path)
    arms, stats = json.loads(path.read_text())
    arms.update({k + "-rank": v for k, v in list(arms.items())})
    report = run(a.e5, arms, root)
    out = Path("clinical-" + a.encoder + "-report.json")
    out.write_text(json.dumps({"extraction": stats, "scores": report}, indent=2))
    print("Completed. Aggregate results in", out, flush=True)
    out.write_text(
        json.dumps(
            {"extraction": stats, "scores": report, "graph_minus_flat": paired(root)},
            indent=2,
        )
    )
    print("Added paired intervals", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    p.add_argument("--encoder", choices=["e5", "bge"], default="e5")
    p.add_argument("--e5", required=True)
    p.add_argument("--mlx", required=True, type=Path)
    main(p.parse_args())
