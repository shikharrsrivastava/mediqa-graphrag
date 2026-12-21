"""Frozen, label-free multilingual cross-encoder features for CPU design checks."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

from evidence import uid
from grader import digest, index, read
from phase1.data import kit


@torch.inference_mode()
def cache(root, weights, out, blank=False):
    if (
        digest(weights / "config.json")
        != "79862295be1538a947e0f56d495ef8d658c3eaebcfb42c7ad96229d195ca745d"
        or digest(weights / "tokenizer.json")
        != "098c131bb4423163db239755e309facaa6850059f850f9f3d88a78344a4b631c"
        or digest(weights / "model.safetensors")
        != "91b323ccf247ec1e3b5925d566230bae7c52de8147e6062b42e250089a3fc80b"
    ):
        raise ValueError("unexpected weights")
    torch.set_num_threads(2)
    t = time.perf_counter()
    rows = read(root / "system.jsonl")
    pairs = sorted({(k[2], r["reference"]) for k, r in index(rows).items()})
    if blank:
        pairs = sorted({(a, "") for a, b in pairs})
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(weights / "tokenizer.json"), pad_token="<pad>"
    )
    net = AutoModelForSequenceClassification.from_pretrained(
        weights, local_files_only=True
    ).eval()
    lengths = {
        s: len(tok.encode(s, add_special_tokens=False))
        for s in {v for pair in pairs for v in pair}
    }
    pairs.sort(key=lambda pair: sum(lengths[x] for x in pair))
    out.mkdir(exist_ok=True, parents=True)
    print("unique pairs", len(pairs), flush=True)
    for start in range(0, len(pairs), 32):
        f = out / f"{start}.npz"
        batch = pairs[start : start + 32]
        hashes = [uid(v) for v in batch]
        if f.exists():
            with np.load(f) as data:
                if list(data["ids"]) != hashes:
                    raise ValueError("stale cache")
            continue
        a, b = zip(*batch)
        inputs = tok(
            list(a),
            list(b),
            padding=True,
            truncation="longest_first",
            max_length=512,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        outp = net(**inputs, output_hidden_states=True)
        h = outp.hidden_states[-1]
        mask = inputs.attention_mask.unsqueeze(-1)
        temp = f.with_suffix(".part.npz")
        np.savez(
            temp,
            ids=hashes,
            mean=((h * mask).sum(1) / mask.sum(1)).numpy(),
            cls=h[:, 0].numpy(),
        )
        temp.replace(f)
        if start % 320 == 0 or start + 32 >= len(pairs):
            print(start + len(batch), round(time.perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    cache(
        kit(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        blank=sys.argv[4:] == ["--blank"],
    )
