"""Separate checkpoints by inference settings. Keep ground truth out of the prediction cache."""
import hashlib
import json
import os


def run_id(args):
    settings = {k: v for k, v in vars(args).items() if k not in ("out", "replay")}
    settings["data"] = os.path.realpath(args.data)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    return f"{args.model}-grid{args.grid}-{digest}"


def save(path, value):
    with open(path + ".tmp", "w") as f:
        json.dump(value, f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)
