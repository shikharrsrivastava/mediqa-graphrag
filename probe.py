"""Handwritten language probes, never included in training. No patient data."""

import argparse
from pathlib import Path

import torch

from conflicts import compare
from features import vectors

CASES = [
    (
        "en",
        "fever",
        "There is no fever.",
        "The patient is afebrile.",
        "There is fever.",
    ),
    (
        "en",
        "pain",
        "The pain is getting worse.",
        "Discomfort has intensified.",
        "The pain is getting better.",
    ),
    (
        "en",
        "bleeding",
        "The bleeding has stopped.",
        "No further blood loss is reported.",
        "The bleeding has not stopped.",
    ),
    (
        "en",
        "side",
        "The left ankle is swollen.",
        "There is swelling around the ankle on the left.",
        "The right ankle is swollen.",
    ),
    ("zh", "fever", "没有发烧。", "体温正常。", "有发烧。"),
    ("zh", "pain", "疼痛正在加重。", "比以前更痛了。", "疼痛正在减轻。"),
    ("zh", "bleeding", "出血已经停止。", "不再流血了。", "出血还没有停止。"),
    ("zh", "side", "左脚踝肿了。", "左侧踝部出现肿胀。", "右脚踝肿了。"),
]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", default="models/e5")
    p.add_argument("--cache", default="runs/probe.sqlite")
    a = p.parse_args()
    torch.set_num_threads(2)
    vec = vectors({x for case in CASES for x in case[2:]}, Path(a.encoder), a.cache)
    passed = signals = 0
    for lang, tag, ref, same, opposite in CASES:
        s = float(vec[ref] @ vec[same])
        o = float(vec[ref] @ vec[opposite])
        passed += int(s > o)
        signals += int(compare(opposite, ref)[1] and not compare(same, ref)[1])
        print(
            lang, tag, f"similar={s:.4f} changed={o:.4f}", "pass" if s > o else "miss"
        )
    print("paraphrase ranked higher", passed, "of", len(CASES))
    print(
        "warning only for changed claim (development probes)", signals, "of", len(CASES)
    )
