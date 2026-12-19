"""Local, frozen multilingual E5. No rater or answer-source features."""

import hashlib
import re
import sqlite3
from pathlib import Path

import numpy as np
import torch

from conflicts import cues
from grader import build, norm, references

REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
}


def verify(root):
    for file, expected in FILES.items():
        with (Path(root) / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Model checksum mismatch for " + file)


def segments(text):
    # Split on sentence boundaries, preserving decimal numbers.
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[。！？!?])|(?<=\.)\s+|\n+", text)
        if s.strip()
    ] or [text]
    return [s[i : i + 300] for s in sentences for i in range(0, max(1, len(s)), 300)]


@torch.inference_mode()
def vectors(texts, root, cache, *, device="cpu", batch_size=12, guard=None):
    if device == "mps" and guard is None:
        raise ValueError("Metal requires a resource guard")
    if guard:
        guard()
    verify(root)
    Path(cache).parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(cache)
    try:
        db.execute("create table if not exists vectors (id text primary key, vec blob)")
        keys = {
            s: hashlib.sha256(
                (
                    REVISION
                    + ("" if device == "cpu" else "|" + device)
                    + "|query|mean1|"
                    + s
                ).encode()
            ).hexdigest()
            for s in texts
        }
        vecs = {}
        for s, k in keys.items():
            hit = db.execute("select vec from vectors where id=?", (k,)).fetchone()
            if hit:
                vecs[s] = np.frombuffer(hit[0], dtype="<f4")
        pending = sorted(set(keys) - set(vecs), key=lambda s: (len(s), s))
        if not pending:
            return vecs
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        net = (
            AutoModel.from_pretrained(root, local_files_only=True, use_safetensors=True)
            .to(device)
            .eval()
        )
        for start in range(0, len(pending), batch_size):
            if guard:
                guard()
            batch = pending[start : start + batch_size]
            tokens = tok(
                ["query: " + x for x in batch],
                padding=True,
                return_tensors="pt",
                truncation=False,
            )
            if tokens.input_ids.shape[1] > 512:
                raise ValueError(
                    "A sentence exceeds 512 tokens. Split long sentences before encoding."
                )
            tokens = tokens.to(device)
            hidden = net(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            emb = (
                torch.nn.functional.normalize(
                    (hidden * mask).sum(1) / mask.sum(1), dim=1
                )
                .cpu()
                .numpy()
            )
            if guard:
                guard()
            with db:
                for s, v in zip(batch, emb):
                    vecs[s] = v
                    db.execute(
                        "insert or replace into vectors values (?,?)",
                        (keys[s], v.astype("<f4").tobytes()),
                    )
        return vecs
    finally:
        db.close()


def semantic(c, refs, emb):
    """Directional evidence support and reference coverage, with uncertainty."""
    cand = np.stack([emb[s] for s in segments(c)])
    support = []
    for ref in refs:
        gold = np.stack([emb[s] for s in segments(ref)])
        matrix = cand @ gold.T
        precision, recall = matrix.max(1), matrix.max(0)
        support.append(
            [
                precision.mean(),
                recall.mean(),
                precision.min(),
                recall.min(),
                matrix.mean(),
            ]
        )
    a = np.array(support)
    return np.r_[a.mean(0), a.max(0), a.std(0)]


def extract(rows, encoder=None, cache=None, judge=None, conflicts=False):
    x = build(rows, judge)
    refs = references(rows)
    if conflicts:
        signals = {k: cues(norm(k[2]), rs) for k, rs in refs.items()}
        x = {k: np.r_[v, signals[k[:4]]] for k, v in x.items()}
    if not encoder:
        return x
    texts = {
        s for k, rs in refs.items() for t in [norm(k[2]), *rs] for s in segments(t)
    }
    emb = vectors(texts, encoder, cache)
    extra = {k: semantic(norm(k[2]), rs, emb) for k, rs in refs.items()}
    return {k: np.r_[v, extra[k[:4]]] for k, v in x.items()}
