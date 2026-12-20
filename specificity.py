"""Retrieve hard negatives only from training cases. Keep in-case references as positives."""

import numpy as np

from evidence import uid


def neighbors(keys, cache):
    bylang = {}
    for l in ["en", "zh"]:
        sub = [k for k in keys if k[1] == l]
        with np.load(cache / f"neighbors-{l}.npz") as data:
            assert [uid(k) for k in sub] == data["ids"].tolist()
            cases = {uid(k[0]): k[0] for k in sub}
            ids = np.asarray([cases[t] for t in data["owners"]])
            bylang[l] = (sub, ids, [data[n] for n in ("sparse", "dense", "late")])
    return bylang
