"""Local bilingual evidence probes. Cache only hashes and probabilities privately."""

import argparse
import hashlib
import json
from pathlib import Path

from grader import digest, read, references


def uid(k):
    return hashlib.sha256(json.dumps(k, ensure_ascii=False).encode()).hexdigest()


def probes():
    pairs = [
        ("There is no fever.", "The patient has a fever.", "The patient is afebrile."),
        (
            "The left leg is swollen.",
            "Only the right leg is swollen.",
            "The left leg has swelling.",
        ),
        (
            "The pain is getting worse.",
            "The pain is improving.",
            "The pain is increasing.",
        ),
        (
            "The wound is not bleeding.",
            "The wound is bleeding.",
            "There is no active bleeding.",
        ),
        ("患者没有发烧。", "患者正在发烧。", "患者无发热。"),
        ("左腿肿胀。", "只有右腿肿胀。", "左腿有肿胀。"),
        ("疼痛在加重。", "疼痛正在减轻。", "越来越疼了。"),
        ("伤口没有出血。", "伤口正在出血。", "伤口无活动性出血。"),
    ]
    return [(r, t) for r, b, g in pairs for t in (b, g)]


def nli(root,device="cpu"):
    import torch
    from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

    if (
        digest(root / "model.safetensors")
        != "91b323ccf247ec1e3b5925d566230bae7c52de8147e6062b42e250089a3fc80b"
    ):
        raise ValueError("Wrong NLI weights")
    if device=="cpu" and not torch.backends.mps.is_available():
        torch.set_num_threads(2)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(root / "tokenizer.json"), pad_token="<pad>"
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        root, local_files_only=True
    ).to(device).eval()

    @torch.inference_mode()
    def run(pairs):
        batch = tok(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        return model(**batch.to(device)).logits.softmax(-1).cpu().numpy()[:, [0, 2]]

    return run


def collect(run, rows, out, size):
    test = run(probes()).reshape(2, 4, 2, 2)
    margins = test[:, :, :, 0] - test[:, :, :, 1]
    print(
        "synthetic better support EN ZH",
        (margins[:, :, 1] > margins[:, :, 0]).sum(1),
        flush=True,
    )
    refs = references(rows)
    todo = [(uid(k), r, k[2]) for k, rs in refs.items() for r in rs]
    todo.sort(key=lambda x: len(x[1]) + len(x[2]))
    with out.open("x") as f:
        for i in range(0, len(todo), size):
            batch = todo[i : i + size]
            pred = run([(r, c) for _, r, c in batch])
            for (key, _, _), v in zip(batch, pred):
                print(json.dumps([key, *map(float, v)]), file=f)
            if i % (size * 20) == 0:
                f.flush()
                print(i, len(todo), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--template", default="private/system.jsonl")
    a = p.parse_args()
    collect(nli(a.root), read(a.template), a.out, 16)
