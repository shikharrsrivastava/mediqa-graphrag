"""CPU-only follow-up on the same frozen features. Compare surrogate losses."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from grader import read
from phase1.data import examples, kit, manifest
from phase1.probes import decode, design, features
from transfer_folds import splits
from transfer_score import measure, panels


def surrogate(z, y, adv, idx, pref, margin, relative):
    diff = z[:, idx[0]] - z[:, idx[1]]
    logits = torch.stack((-diff, torch.full_like(diff, margin), diff), dim=-1) / (
        margin * 0.5
    )
    ce = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), pref.flatten().long() + 1
    )
    costs = [(z - y).square().mean(), ce]
    if relative:
        centered = z - z.mean(1, keepdim=True)
        norm = centered / (centered.square().mean(1, keepdim=True) + margin**2).sqrt()
        corr = torch.nn.functional.cosine_similarity(
            norm.flatten(), (adv - adv.mean()).flatten(), dim=0
        )
        costs.append(1 - corr)
    return torch.stack(costs).mean()


def fit(x, y, adv, idx, pref, mask, margin, relative):
    a, b, test, c = design(x, y, mask, 0.25)
    w = torch.tensor(np.linalg.solve(a + np.eye(len(a)), b), requires_grad=True)
    centered = x[mask] - x[mask].mean((0, 1))
    tr = torch.tensor(centered / np.sqrt(np.mean(np.sum(centered**2, axis=-1))))
    panel, rel, vote = (torch.tensor(t[mask]) for t in [y, adv, pref])
    opt = torch.optim.LBFGS([w], max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            surrogate(tr @ w + c, panel, rel, idx, vote, margin, relative)
            + w.square().sum() / panel.numel()
        )
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        loss.backward()
        return loss

    opt.step(closure)
    return np.clip(test @ w.detach().numpy() + c, 0, 1)


def run(root, out):
    torch.set_num_threads(1)
    rows = read(root / "system.jsonl")
    gold = read(root / "ratings.jsonl")
    groups, _ = examples(rows, gold)
    _, locked = manifest(rows)
    p = panels(rows, gold, root / "official_scorer.py")
    keys = [k for g, *_ in p.values() for b in g for k in b]
    f = features(out / "pairs", groups)
    result = {}
    d = out / "loss"
    d.mkdir(exist_ok=True)
    for seed, folds in [(2027, locked), (73, list(splits(rows, 73, True)))]:
        with np.load(out / f"pred{seed}.npz") as a:
            vals = {
                n: dict(zip(keys, a[n], strict=True))
                for n in ("submitted_recipe", "primary")
            }
        for name in ("pair_ce", "three"):
            raw = {}
            for blocks, y, adv, idx, pref in p.values():
                x = np.array([[f[k[:4]][0] for k in a] for a in blocks])
                for tr, te in folds:
                    mask = np.array([b[0][0] in tr for b in blocks])
                    held = [b for b in blocks if b[0][0] in te]
                    z = fit(
                        x,
                        y.mean(2),
                        adv,
                        idx,
                        pref,
                        mask,
                        0.25 / y.shape[2],
                        name == "three",
                    )
                    for group, v in zip(held, z, strict=True):
                        if raw.keys() & set(group):
                            raise ValueError("duplicate")
                        raw.update(zip(group, v, strict=True))
            vals[name] = decode(raw, groups)
        result[seed] = {n: measure(p, v, detail=True) for n, v in vals.items()}
        for n, z in result[seed].items():
            print(seed, n, *(np.round(z[l], 6) for l in ("en", "zh")), flush=True)
        np.savez(
            d / f"pred{seed}.npz", **{n: [v[k] for k in keys] for n, v in vals.items()}
        )
    (out / "loss.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(kit(sys.argv[1]), Path(sys.argv[2]))
