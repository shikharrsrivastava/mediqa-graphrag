"""Download the exact public weights for the optional offline experiments."""

import argparse
from pathlib import Path

from fetch import fetch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--qwen", action="store_true")
    a = p.parse_args()
    nli = "https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/resolve/0a71e92a985b6e1ad1828cf67ce9c459639c1dca/"
    for name, sha in {
        "model.safetensors": "91b323ccf247ec1e3b5925d566230bae7c52de8147e6062b42e250089a3fc80b",
        "config.json": "79862295be1538a947e0f56d495ef8d658c3eaebcfb42c7ad96229d195ca745d",
        "tokenizer.json": "098c131bb4423163db239755e309facaa6850059f850f9f3d88a78344a4b631c",
    }.items():
        fetch(nli + name, Path("models/nli") / name, sha)
    if a.qwen:
        fetch(
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "models/judge.gguf",
            "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        )
