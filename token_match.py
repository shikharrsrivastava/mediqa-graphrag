"""Private, label-free contextual token features. No generation or patient API."""

import argparse
import time
from pathlib import Path

import numpy as np

from evidence import uid
from grader import norm, read, references, write


def encode(texts, root):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from features import verify

    verify(root)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    model = AutoModel.from_pretrained(
        root, local_files_only=True, use_safetensors=True
    ).eval()
    torch.set_num_threads(2)
    result = {}
    # Use all answer tokens. Window unusually long references without dropping the tail.
    prefix = tok.encode("query:", add_special_tokens=False)
    work = []
    for s in sorted(texts):
        ids = tok.encode(s, add_special_tokens=False) or [tok.unk_token_id]
        for j in range(0, len(ids), 480):
            work.append((s, ids[j : j + 480]))
    work.sort(key=lambda z: len(z[1]))
    with torch.inference_mode():
        bag = {}
        for j in range(0, len(work), 16):
            batch = work[j : j + 16]
            ids = [tok.build_inputs_with_special_tokens(prefix + v) for _, v in batch]
            x = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            out = model(**x, output_hidden_states=True)
            # Middle layer for lexical context and final layer for semantic matches.
            hs = torch.stack([out.hidden_states[8], out.last_hidden_state], 1)
            hs = torch.nn.functional.normalize(hs, dim=3).numpy()
            start = 1 + len(prefix)
            for i, (s, v) in enumerate(batch):
                bag.setdefault(s, []).append(hs[i, :, start : start + len(v)].copy())
            if j % 400 == 0:
                print("Encoded", j, len(work), flush=True)
    for s, vs in bag.items():
        result[s] = np.concatenate(vs, axis=1)
    return result


def match(a, b):
    sim = a @ b.transpose(0, 2, 1)
    result = []
    for scores in (sim.max(2), sim.max(1)):
        result.extend(
            [scores.mean(1), scores.std(1), np.quantile(scores, 0.15, axis=1)]
        )
    return np.concatenate(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("system")
    p.add_argument("encoder")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    start = time.monotonic()
    refs = references(read(args.system))
    texts = {s for k, rr in refs.items() for s in [norm(k[2]), *rr]}
    vec = encode(texts, args.encoder)
    print(
        "texts",
        len(texts),
        "encode seconds",
        round(time.monotonic() - start, 2),
        flush=True,
    )
    pairs = {}
    rows = []
    for k, rr in refs.items():
        c = norm(k[2])
        for r in rr:
            pairs[c, r] = match(vec[c], vec[r])
        rows.append([uid(k), [[uid(r), pairs[c, r].tolist()] for r in rr]])
    write(args.out, rows)
    print("answers", len(rows), "seconds", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
