"""Fetch only the pinned public scorer and optionally the E5 encoder. No data access."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from grader import SCORER

URL = "https://raw.githubusercontent.com/wyim/MEDIQA-MULTIREFEVAL-2027/9727953c5c0a2c85e5aa9aef5cf487b09a794b79/code/mediqa_multirefeval_script.py"


def fetch(url, path, expected):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=240) as source, tmp.open("wb") as out:
            copyfileobj(source, out)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Incorrect digest for " + path.name)
        tmp.rename(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Existing file does not match pinned digest: " + path.name)
    print("verified", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--e5", action="store_true")
    p.add_argument(
        "--mirror",
        action="store_true",
        help="Use the ModelScope mirror for model files",
    )
    a = p.parse_args()
    fetch(URL, "official_scorer.py", SCORER)
    if a.e5:
        from features import FILES, REVISION

        base = (
            "https://modelscope.cn/models/intfloat/multilingual-e5-small/resolve/master/"
            if a.mirror
            else "https://huggingface.co/intfloat/multilingual-e5-small/resolve/"
            + REVISION
            + "/"
        )
        for filename, sha in FILES.items():
            fetch(base + filename, Path("models/e5") / filename, sha)
