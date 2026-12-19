"""Run an approved local ChatML GGUF with the same prompt and budget per retrieval method."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from features import segments, vectors
from grader import norm
from graph_generate import DEMO, generate
from graph_retrieval import EvidenceGraph


def run(args):
    from llama_cpp import Llama, llama_supports_gpu_offload

    if args.gpu and not llama_supports_gpu_offload():
        raise RuntimeError("Install a GPU-enabled llama.cpp binding first")
    with args.model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != args.sha256:
            raise ValueError("Model fingerprint mismatch")
    examples = DEMO
    if args.input:
        cases = json.loads(args.input.read_text())
        examples = [(x["references"], x["claim"]) for x in cases[: args.limit]]
    docs = [
        ([segments(norm(r)) for r in refs if norm(r) and norm(r) != norm(c)], norm(c))
        for refs, c in examples
    ]
    if not docs or any(len(d) < 2 for d, c in docs):
        raise ValueError("Require two non-self sources per example")
    emb = vectors(
        {x for d, c in docs for x in [c] + sum(d, [])},
        args.encoder,
        "private/vectors.sqlite",
    )
    model = Llama(
        model_path=str(args.model),
        n_ctx=2048,
        n_gpu_layers=-1 if args.gpu else 0,
        n_threads=2,
        n_threads_batch=2,
        seed=2027,
        chat_format="chatml",
        verbose=False,
    )
    try:
        with args.out.open("x", encoding="utf8") as f:
            for i, (d, c) in enumerate(docs):
                g = EvidenceGraph(d, emb)
                for m in (
                    ["dense", "consensus"] if i % 2 == 0 else ["consensus", "dense"]
                ):
                    start = time.perf_counter()
                    trace = generate(model, g, c, m)
                    print(
                        json.dumps(
                            dict(
                                example=i,
                                method=m,
                                seconds=time.perf_counter() - start,
                                trace=trace,
                            ),
                            ensure_ascii=False,
                        ),
                        file=f,
                        flush=True,
                    )
        print("Completed", len(docs), "paired comparisons. Keep output private.")
    finally:
        model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--input", type=Path)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("private/paired-pilot.jsonl"))
    run(p.parse_args())
