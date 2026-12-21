"""Atomic fold checkpoints. Store only numeric predictions and verification hashes."""

import hashlib
import json
from pathlib import Path

from grader import digest


def signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def configure(out, config, resume):
    metadata = out / "config.json"
    config = dict(
        config,
        code={
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in ("checkpoint", "model", "data", "run")
        },
    )
    if resume:
        if not metadata.is_file() or json.loads(metadata.read_text()) != config:
            raise ValueError("Incompatible code, environment, or run configuration")
    else:
        with metadata.open("x") as f:
            json.dump(config, f, indent=2)
    return signature(config)


def fold_file(out, fold, run_id, held, scores=None):
    keys = [k for g in held for k in g.keys]
    path = out / f"fold-{fold + 1}.json"
    token = signature([run_id, fold, keys])
    if scores is not None:
        if set(scores) != set(keys) or path.exists():
            raise ValueError("fold mismatch or overwrite")
        values = [float(scores[k]) for k in keys]
    else:
        if not path.exists():
            return None
        payload = json.loads(path.read_text())
        values = payload["values"]
        if signature([token, values]) != payload["digest"]:
            raise ValueError("checkpoint mismatch")
    if (
        len(keys) != len(set(keys))
        or len(values) != len(keys)
        or any(not 0 <= v <= 1 for v in values)
    ):
        raise ValueError("invalid fold scores")
    if scores is not None:
        temp = path.with_suffix(".part")
        temp.write_text(
            json.dumps(
                {"digest": signature([token, values]), "values": values},
                allow_nan=False,
            )
        )
        temp.replace(path)
    return dict(zip(keys, values, strict=True))
