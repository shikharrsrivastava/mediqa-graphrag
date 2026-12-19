"""Local, fabricated-only CPU throughput and contradiction sanity checks."""

import argparse
import time
from pathlib import Path

import numpy as np

from evidence import probes
from quantized import judge


def benchmark(run):
    start = time.perf_counter()
    z = run(probes()).reshape(2, 4, 2, 2)
    d = z[:, :, :, 0] - z[:, :, :, 1]
    print(
        "Supported above contradiction EN ZH",
        (d[:, :, 1] > d[:, :, 0]).sum(1),
        "seconds",
        round(time.perf_counter() - start, 2),
        flush=True,
    )
    synthetic = [
        (
            "The left foot is swollen and there is no fever. The swelling started yesterday and walking has become uncomfortable. The skin is intact and there is no bleeding. The patient has not noticed any discharge. The cause is uncertain.",
            "The person reports swelling of the left foot since yesterday. Walking causes discomfort. There is no bleeding or discharge and there is no fever. The cause cannot be inferred from the description.",
        ),
        (
            "左脚从昨天开始肿胀，走路时感到不舒服。没有发烧。皮肤完整，没有出血，患者也没有发现分泌物。根据描述无法确定原因。",
            "患者昨天开始出现右脚肿胀，并且走路不舒服。患者没有发烧或出血，也没发现分泌物。根据这些信息无法判断确切原因。",
        ),
    ]
    start = time.perf_counter()
    result = run(synthetic * 3)
    seconds = time.perf_counter() - start
    if not np.isfinite(result).all():
        raise ValueError("Invalid logits")
    print(
        "seconds per fabricated pair",
        round(seconds / 6, 3),
        "illustrative 4725-pair hours",
        round(seconds * 4725 / 21600, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    a = p.parse_args()
    benchmark(judge(a.model))
