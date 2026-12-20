"""Fit one shared encoder per fold. Only score the complete out-of-fold predictions."""

import argparse
import json
import math
import os
import random
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import get_linear_schedule_with_warmup

from grader import index, read, render, write
from phase1.data import LOCK, SEED, examples, kit, manifest
from phase1.model import MODEL, REVISION, build, encode, objective, ties, tokenizer

EPOCHS = 2
ACCUM = 4
BASELINE = {"en": 0.42926543871617384, "zh": 0.48806637474659187}


def forward(net, groups, tok, device, amp):
    inputs = {k: v.to(device) for k, v in encode(groups, tok).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext():
        pred = net(inputs, groups)
    if not torch.isfinite(pred).all():
        raise ValueError("non-finite prediction")
    return pred, list(inputs["input_ids"].shape)


def train(net, groups, targets, tok, device, amp, seed, dry):
    n_epochs, accum = (1, 1) if dry else (EPOCHS, ACCUM)
    steps = n_epochs * math.ceil(len(groups) / accum)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(seed)
    net.train()
    for epoch in range(n_epochs):
        rng.shuffle(groups)
        errors = []
        for start in range(0, len(groups), accum):
            batch = groups[start : start + accum]
            opt.zero_grad(set_to_none=True)
            for g in batch:
                p, shape = forward(net, [g], tok, device, amp)
                loss = objective(p, [g], targets)
                (loss / len(batch)).backward()
                errors.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            if dry:
                before = net.head.weight.detach().clone()
                if not any(
                    p.grad is not None and p.grad.abs().max() > 0
                    for p in net.backbone.parameters()
                ):
                    raise ValueError("no backbone gradients")
            if not dry and start % 100 == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "groups",
                    start + len(batch),
                    "/",
                    len(groups),
                    flush=True,
                )
            opt.step()
            schedule.step()
            if dry:
                if torch.equal(before, net.head.weight):
                    raise ValueError("optimizer did not step")
                print("train", shape, "candidate labels", len(p))
        print(
            "epoch",
            epoch + 1,
            "loss",
            round(torch.stack(errors).mean().item(), 6),
            flush=True,
        )


@torch.inference_mode()
def evaluate(net, groups, tok, device, amp, dry):
    net.eval()
    scores = {}
    batches = [groups] if dry else ([g] for g in groups)
    for batch in batches:
        p, shape = forward(net, batch, tok, device, amp)
        if dry:
            print("held", shape, "grades", len(p))
        for g, part in zip(batch, p.split([len(g.keys) for g in batch]), strict=True):
            raw = part.tolist()
            decoded = ties(raw, len(g.refs[0]))
            # Random tiny networks can collapse after tie decoding. Smoke-test the
            # scorer on their continuous outputs. Never report this as validation.
            scores.update(zip(g.keys, raw if dry else decoded, strict=True))
    return scores


def official(root, out, rows, truth, pred):
    if (
        set(pred) != {k[:-1] for k in index(rows)}
        or index(rows).keys() != index(truth, True).keys()
    ):
        raise ValueError("incorrect scorer coverage")
    write(out / "prediction.jsonl", render(rows, pred))
    write(out / "gold.jsonl", truth)
    with (out / "scorer.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(root / "official_scorer.py"),
                str(out / "gold.jsonl"),
                str(out / "prediction.jsonl"),
                str(out / "scores.json"),
            ],
            check=True,
            stdout=log,
            stderr=log,
        )
    scores = json.loads((out / "scores.json").read_text())
    (out / "gold.jsonl").unlink()
    values = {l: scores[f"ALL-{l}-ALL-3scoring-mean"] for l in ("en", "zh")}
    if any(not -1 <= s <= 1 for s in values.values()):
        raise ValueError("undefined composite, inspect scores.json")
    return values


def run(a):
    os.umask(0o077)
    start = perf_counter()
    dry = a.dry_run
    if not dry and a.device != "cuda":
        raise ValueError("full run expects --device cuda")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    if dry and a.device == "cpu":
        torch.set_num_threads(2)
    amp = a.device == "cuda" and torch.cuda.is_bf16_supported()
    root = kit(a.kit)
    rows = read(root / "system.jsonl")
    truth = read(root / "ratings.jsonl")
    lookup, folds = manifest(rows)
    groups, targets = examples(rows, truth)
    print("locked 91 groups, held encounters", [len(te) for _, te in folds], flush=True)
    tok = tokenizer(a.model, a.revision)
    out = a.out or Path("private/phase1") / ("smoke" if dry else "cv")
    out.mkdir(parents=True, exist_ok=dry)
    if dry:
        from tempfile import mkdtemp

        out = Path(mkdtemp(dir=out))
    (out / "config.json").write_text(
        json.dumps(
            {
                "dry": dry,
                "split": LOCK,
                "seed": SEED,
                "model": a.model,
                "revision": a.revision,
                "device": a.device,
                "bf16": amp,
                "torch": torch.__version__,
                "epochs": 1 if dry else EPOCHS,
            },
            indent=2,
        )
    )
    predictions = {}
    for fold, (tr, te) in enumerate(folds):
        if dry:
            # Two unrelated encounters exercise all nine dimensions and the rater joins.
            first = min(te)
            te = {first, next(e for e in sorted(te) if lookup[e] != lookup[first])}
        train_groups = [g for g in groups if g.encounter in tr]
        held = [g for g in groups if g.encounter in te]
        if dry:
            train_groups = [next(g for g in train_groups if g.keys[0][1] == "zh")]
        y = {k: v for k, v in targets.items() if k[0] in tr}
        if any(k in y for g in held for k in g.keys):
            raise ValueError("held labels")
        print(
            "fold",
            fold + 1,
            "train groups",
            len(train_groups),
            "held groups",
            len(held),
            flush=True,
        )
        torch.manual_seed(SEED + fold)
        net = build(a.model, a.revision, tok, dry).to(a.device)
        train(net, train_groups, y, tok, a.device, amp, SEED + fold, dry)
        scores = evaluate(net, held, tok, a.device, amp, dry)
        if predictions.keys() & scores.keys():
            raise ValueError("duplicate fold")
        predictions.update(scores)
        del net
        if dry:
            rows = [r for r in rows if r["encounter_id"] in te]
            truth = [r for r in truth if r["encounter_id"] in te]
            break
        write(
            out / f"fold-{fold + 1}.jsonl",
            render([r for r in rows if r["encounter_id"] in te], scores),
        )
        print("elapsed seconds", round(perf_counter() - start), flush=True)
    scores = official(root, out, rows, truth, predictions)
    print(
        "scorer OK", len(rows), "rows", round(perf_counter() - start, 1), "seconds", out
    )
    if dry:
        print("SMOKE ONLY, random tiny model")
    else:
        print(
            "official",
            scores,
            "strict deltas",
            {l: v - BASELINE[l] for l, v in scores.items()},
        )
        print(
            "Peak CUDA allocation GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, default=Path("private/startingkit.zip"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--dry-run", action="store_true")
    run(ap.parse_args())
