"""Local Qwen support probe. Evaluate fixed label logits without generating free text."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from evidence import probes
from grader import read


def judge(path):
    from llama_cpp import Llama

    with Path(path).open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if fingerprint not in {
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94",
    }:
        raise ValueError("Unexpected judge hash")
    llm = Llama(
        model_path=str(path),
        n_ctx=1024,
        n_batch=512,
        n_threads=2,
        n_threads_batch=2,
        verbose=False,
    )

    def tokens(text):
        return llm.tokenize(text.encode(), add_bos=False, special=False)

    labels = [tokens(s) for s in ["A", "B", "C"]]
    if any(len(a) != 1 for a in labels):
        raise ValueError("Invalid labels")
    ids = [a[0] for a in labels]
    prefix = llm.tokenize(
        b"<|im_start|>system\nCompare the candidate with the expert reference. A = supported, B = unclear, C = contradictory. Answer only A, B or C.<|im_end|>\n<|im_start|>user\nReference: ",
        add_bos=False,
        special=True,
    )
    suffix = llm.tokenize(
        b"<|im_end|>\n<|im_start|>assistant\n", add_bos=False, special=True
    )
    llm.eval(prefix)

    def run(pairs):
        out = []
        for ref, cand in pairs:
            llm.n_tokens = len(prefix)
            llm.eval(
                tokens(ref)[:420]
                + tokens("\nCandidate: ")
                + tokens(cand)[:420]
                + suffix
            )
            scores = np.array([llm._ctx.get_logits()[int(i)] for i in ids])
            e = np.exp(scores - scores.max())
            out.append((e / e.sum())[[0, 2]])
        return np.array(out)

    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--template", default="private/system.jsonl")
    a = p.parse_args()
    run = judge(a.model)
    if a.out:
        from evidence import collect

        collect(run, read(a.template), a.out, 1)
    else:
        z = run(probes()).reshape(2, 4, 2, 2)
        d = z[:, :, :, 0] - z[:, :, :, 1]
        print("better support EN ZH", (d[:, :, 1] > d[:, :, 0]).sum(1), flush=True)
        print("margins", np.round(d, 3))
