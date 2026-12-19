"""Optional noncommercial Qwen 2.5 3B research probe. See COMPUTE.md."""

from fetch import fetch

if __name__ == "__main__":
    fetch(
        "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/f302c64a2269a69fb27b2f9473b362f5bb8e78d8/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        "models/qwen3b.gguf",
        "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94",
    )
