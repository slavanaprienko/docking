"""Verify the frozen kit and run the official Headwaters validation worker once per engine."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MODELS = ("rill", "flint", "canopy")
ROOT = Path("/work/frozen")
INPUTS = Path("/work/inputs")
RESULTS = Path("/work/results")
PACKET = {
    "reader.py": "cef9e94a8d5e22e47d46a853b297c02aa10d57d58e0ad6718e00c0b5736489b2",
    "validation.zip": "666a313f32752d6c389e3525e69b6b73a17c6a15f52ccb5b0b5e5c653aeb62af",
    "worker.py": "119fb07ff66eeee7f330a481067eead75f176db4a9003259203ffafc4129e76c",
}
WORKERS = 12
TIMEOUT = 300


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def invocation(name):
    if name not in MODELS:
        raise ValueError("Undefined candidate")
    return [str(ROOT / "isolated"), name]


def verify(root):
    if set(f.name for f in root.iterdir()) != set(PACKET):
        raise ValueError("Expected only the Headwaters validation inputs and runner")
    for name, expected in PACKET.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Changed Headwaters input {name}")


def main():
    if os.geteuid() == 0 or any(RESULTS.iterdir()):
        raise RuntimeError("Start a fresh validation as an unprivileged user")
    verify(INPUTS)
    subprocess.run([ROOT / "isolated", "--probe", INPUTS / "reader.py"], check=True)
    for model in MODELS:
        print(f"Validating {model}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                INPUTS / "worker.py",
                "--workers",
                str(WORKERS),
                "--timeout",
                str(TIMEOUT),
                INPUTS / "validation.zip",
                RESULTS / model,
                *invocation(model),
            ],
            check=True,
        )
        record = json.loads((RESULTS / model / "settings.json").read_text())
        if record["role"] != "validation" or record["cases"] != 607:
            raise RuntimeError("Unexpected validation roster")


if __name__ == "__main__":
    main()
