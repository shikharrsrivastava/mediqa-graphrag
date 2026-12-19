"""Optional BGE-M3 dense CLS comparison, public pinned model only."""

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from evidence import uid
from mac_guard import batches

REV = "5617a9f61b028005a4858fdac845db406aefb181"
SHA = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"


def model_path():
    from huggingface_hub import snapshot_download

    folder = Path(
        snapshot_download(
            "BAAI/bge-m3",
            revision=REV,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "pytorch_model.bin",
            ],
        )
    )
    with (folder / "pytorch_model.bin").open("rb") as weight_file:
        fingerprint = hashlib.file_digest(weight_file, "sha256").hexdigest()
    if fingerprint != SHA:
        raise ValueError("BGE weights mismatch")
    return folder


def encode(texts, guard):
    import torch
    from transformers import AutoModel, AutoTokenizer

    guard()
    folder = model_path()
    db = sqlite3.connect("private/clinical-bge.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS emb(k TEXT PRIMARY KEY, v BLOB)")
    out = {}
    for s in texts:
        row = db.execute("SELECT v FROM emb WHERE k=?", (uid([REV, s]),)).fetchone()
        if row:
            out[s] = np.frombuffer(row[0], dtype="<f4")
    todo = sorted(set(texts) - set(out), key=lambda s: (len(s), s))
    if todo:
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = (
            AutoModel.from_pretrained(
                folder,
                local_files_only=True,
                weights_only=True,
                torch_dtype=torch.float16,
            )
            .eval()
            .to("mps")
        )
        with torch.inference_mode():
            for batch in batches(todo, guard, 8):
                data = tok(batch, padding=True, return_tensors="pt").to("mps")
                vec = (
                    torch.nn.functional.normalize(
                        model(**data).last_hidden_state[:, 0].float(), dim=1
                    )
                    .cpu()
                    .numpy()
                )
                with db:
                    for s, v in zip(batch, vec, strict=True):
                        db.execute(
                            "INSERT INTO emb VALUES (?,?)",
                            (uid([REV, s]), v.astype("<f4").tobytes()),
                        )
                        out[s] = v
    db.close()
    return out
