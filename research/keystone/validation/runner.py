"""Run one complete frozen validation submission without access to the key."""

import json
import os
import subprocess
import sys

from research.tributary.validation.runner import (
    ROOT,
    INPUTS,
    RESULTS,
    WORKERS,
    TIMEOUT,
    verify,
)

COMMAND = [str(ROOT / "isolated")]


def main():
    if os.geteuid() == 0 or any(RESULTS.iterdir()):
        raise RuntimeError("Use an empty validation folder and unprivileged runner")
    verify(INPUTS)
    subprocess.run([*COMMAND, "--probe", INPUTS / "reader.py"], check=True)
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
            RESULTS / "truss",
            *COMMAND,
        ],
        check=True,
    )
    settings = json.loads((RESULTS / "truss/settings.json").read_bytes())
    if settings["role"] != "validation" or settings["cases"] != 607:
        raise RuntimeError("Not the full Headwaters validation packet")


if __name__ == "__main__":
    main()
