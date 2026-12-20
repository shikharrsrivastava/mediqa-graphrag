"""From the original V3 directory run python3 ~/Downloads/replay_v3.py [--plan]."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path


def read_only(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def key(mode, item):
    from clinical_mlx import REVISION, TASK, prompt

    return json.dumps(
        [REVISION, mode, TASK if mode == "extract" else prompt(*item), item],
        ensure_ascii=False,
    )


def lookup(db, k):
    row = db.execute("SELECT value FROM memo WHERE k=?", (k,)).fetchone()
    return json.loads(row[0]) if row else None


def extract(db, items, fixes):
    from clinical_graph import parse
    from grader import norm

    out = {}
    seen = set()
    changed = 0
    for text in items:
        k = key("extract", text)
        raw = lookup(db, k)
        if raw is None:
            raise ValueError("Missing original extraction. No inference started.")
        h = hashlib.sha256(k.encode()).hexdigest()
        if h in fixes:
            seen.add(h)
            rows = fixes[h]
            if "".join(r[0] for r in rows) != norm(text):
                raise ValueError("Source mismatch")
            old, ok = parse(text, raw)
            raw = json.dumps(rows)
            new, valid = parse(text, raw)
            if ok or not valid:
                raise ValueError("Unexpected replacement")
            changed += int(old != new)
        out[text] = raw
    if seen != set(fixes):
        raise ValueError("Overlay does not match the current extraction set")
    print("Overlay entries", len(seen), "changed parsed records", changed, flush=True)
    return out


def partition(source, extra, items):
    found = {}
    missing = []
    with closing(read_only(source)) as db:
        for pair in items:
            result = lookup(db, key("judge", pair))
            if result is None:
                missing.append(pair)
            else:
                found[pair] = result
    if extra.exists():
        with closing(read_only(extra)) as db:
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memo'"
            ).fetchone():
                for pair in missing:
                    result = lookup(db, key("judge", pair))
                    if result is not None:
                        found[pair] = result
    return found, [p for p in missing if p not in found]


def save(path, x):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False, indent=2))
    tmp.replace(path)


def main():
    os.umask(0o077)
    args = argparse.ArgumentParser()
    args.add_argument("--plan", action="store_true")
    args.add_argument("--overlay", default="overlay-410e903bb4b030ed.json")
    a = args.parse_args()
    base = Path(
        os.getenv("MEDIQA_BASE", str(Path.home() / "Downloads/mediqa-graphrag-mac-m2"))
    ).resolve()
    v2 = Path(
        os.getenv("MEDIQA_V2", str(Path.home() / "Downloads/mediqa-graphrag-graph-v2"))
    ).resolve()
    py = base / ".mac-venv/bin/python"
    mlx = v2 / ".mlx/bin/python"
    src = Path.cwd()
    orig = Path("private/v3-e5")
    baseline = Path("clinical-e5-report.json")
    if (
        not (orig / "paired.json").exists()
        or not baseline.exists()
        or "graph_minus_flat" not in json.loads(baseline.read_text())
    ):
        sys.exit(
            "Wait for the original E5 run to finish in the clinical-v3 folder, then retry."
        )
    if not py.exists() or not mlx.exists():
        sys.exit("Keep the earlier mac-m2 and graph-v2 folders in Downloads.")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    if Path(sys.prefix) != base / ".mac-venv":
        os.execv(str(py), [str(py), "-I", str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(src))
    import clinical
    from clinical_score import run
    from features import vectors
    from grader import SCORER, digest, read
    from mac_guard import Guard

    if digest("official_scorer.py") != SCORER:
        sys.exit("Scorer mismatch")
    clinical.setup(Path.home() / "Downloads")
    folder = Path("private/recovery-v1")
    path = folder / Path(a.overlay).name
    h = digest(path)[:16]
    if path.name != f"overlay-{h}.json":
        sys.exit("Overlay checksum mismatch")
    fixes = json.loads(path.read_text())
    root = folder / ("evaluation-" + h)
    temp = root / "private"
    temp.mkdir(parents=True, exist_ok=True)
    source = Path("private/clinical.sqlite")
    e5 = str(base / "models/e5")

    def cached(items):
        with closing(read_only(source)) as db:
            return extract(db, items, fixes)

    def embed(texts):
        return vectors(
            texts,
            e5,
            str(temp / "vectors.sqlite"),
            device="mps",
            guard=Guard(),
            batch_size=24,
        )

    def judge(pairs):
        import gc

        import torch

        gc.collect()
        torch.mps.empty_cache()
        found, missing = partition(source, temp / "clinical.sqlite", pairs)
        print(
            "Judge pairs",
            len(pairs),
            "reused",
            len(found),
            "new",
            len(missing),
            flush=True,
        )
        if a.plan:
            sys.exit(0)
        if missing:
            save(temp / "tasks.json", missing)
            subprocess.run(
                [str(mlx), str(src / "clinical_mlx.py"), "judge"], cwd=root, check=True
            )
            found.update(
                zip(
                    missing,
                    json.loads((temp / "answers.json").read_text()),
                    strict=True,
                )
            )
        return found

    path = root / "features.json"
    if not path.exists():
        arms, stats = clinical.prepare(
            read("private/system.jsonl"), cached, embed, judge
        )
        save(path, [arms, stats])
    elif a.plan:
        print("Features complete. No further judging required.")
        return
    arms, stats = json.loads(path.read_text())
    arms.update({k + "-rank": v for k, v in list(arms.items())})
    report = run(e5, arms, root)
    delta = {}
    for name, metrics in report.items():
        ref = json.loads((orig / name / "scores.json").read_text())
        delta[name] = {k: v - ref[k] for k, v in metrics.items() if "3scoring" in k}
    pair = root / "vs-original.json"
    if not pair.exists():
        tmp = root / "vs-original.tmp"
        tmp.unlink(missing_ok=True)
        with (root / "comparison.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "compare.py",
                    "private/ratings.jsonl",
                    str(orig / "graph-2027"),
                    str(root / "graph-2027"),
                    "--scorer",
                    "official_scorer.py",
                    "--draws",
                    "500",
                    "--summary",
                    str(tmp),
                ],
                stdout=log,
                check=True,
            )
        tmp.replace(pair)
    output = Path("recovered-" + h + "-report.json")
    save(
        output,
        {
            "extraction": stats,
            "scores": report,
            "changes": delta,
            "graph_minus_flat": clinical.paired(root),
            "recovered_minus_original_graph": json.loads(pair.read_text()),
        },
    )
    print("Aggregate report", output)


if __name__ == "__main__":
    main()
