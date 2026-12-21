"""Widen Contest without changing its inputs, losses or training split."""

import sys
from pathlib import Path
import torch
from .train import load, fit


def run(root):
    torch.set_float32_matmul_precision("high")
    data = load(root / "bank")
    for label, lr in (("wide", 0.002), ("slow", 0.0007)):
        out = root / label
        (out / "checkpoints").mkdir(parents=True, exist_ok=False)
        for seed in (41, 113, 997):
            print(label, lr, seed, flush=True)
            fit(seed, data, out, width=512, learning_rate=lr)
    print("complete", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
