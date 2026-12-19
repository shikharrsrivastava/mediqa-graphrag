"""Optional Apple Silicon 4-bit judge. Only accepts the bundled fabricated diagnostic."""

import json
import time
import unicodedata
from pathlib import Path

from mac_guard import check, preflight
from polarity_probes import DIAGNOSTIC

MODEL = "mlx-community/Qwen3-4B-4bit"
REVISION = "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25"


def prompt(ref, q):
    return [
        {
            "role": "system",
            "content": "Compare the candidate with the expert reference. A = supported, B = unclear, C = contradictory. Answer only A, B or C.",
        },
        {"role": "user", "content": f"Reference: {ref}\nCandidate: {q}"},
    ]


def main():
    preflight()
    import mlx.core as mx
    import psutil
    from Foundation import NSProcessInfo
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    info = NSProcessInfo.processInfo()

    def guard():
        check(info.thermalState(), psutil.virtual_memory().available)

    guard()
    if not mx.metal.is_available():
        raise RuntimeError("Metal unavailable")
    folder = snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "merges.txt"],
    )
    guard()
    model, tokenizer = load(folder)
    labels = [tokenizer.encode(s, add_special_tokens=False) for s in "ABC"]
    if any(len(z) != 1 for z in labels):
        raise RuntimeError("Expected single-token labels")
    ids = mx.array([z[0] for z in labels])
    start = time.monotonic()
    result = []
    for i, line in enumerate(DIAGNOSTIC):
        q, *refs = [
            " ".join(unicodedata.normalize("NFKC", s).casefold().split())
            for s in line.split("|")
        ]
        row = []
        for ref in refs:
            guard()
            tokens = tokenizer.apply_chat_template(
                prompt(ref, q),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(tokens, "keys"):
                tokens = tokens["input_ids"]
            logits = model(mx.array([tokens]))[0, -1]
            p = mx.softmax(mx.take(logits.astype(mx.float32), ids)).tolist()
            row.append([p[0], p[2]])
        result.append(row)
        print("Scored", i + 1, "of", len(DIAGNOSTIC), flush=True)
    guard()
    Path("private").mkdir(exist_ok=True)
    Path("private/qwen-mlx.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in result)
    )
    print("Qwen3 inference seconds", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
