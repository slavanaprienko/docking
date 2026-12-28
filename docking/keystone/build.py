"""Compile the directional polar and receptor response kernels for the CPU models."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from docking.tributary.build import headers


def build(module="key"):
    if module not in ("key", "skin", "lagoon", "chime", "intaglio", "trellis"):
        raise ValueError("Unknown native model")
    here = Path(__file__).resolve().parent
    lib = "_" + module + sysconfig.get_config_var("EXT_SUFFIX")
    args = shlex.split(os.environ.get("CXX", "c++")) + [
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-ffp-contract=off",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-isystem",
        headers(),
        "-I" + sysconfig.get_path("include"),
    ]
    if sys.platform == "darwin":
        args += ["-undefined", "dynamic_lookup"]
    with TemporaryDirectory(dir=here) as out:
        binary = Path(out) / lib
        subprocess.run(
            [*args, str(here / (module + ".cpp")), "-o", str(binary)], check=True
        )
        binary.replace(here / lib)


if __name__ == "__main__":
    for model in sys.argv[1:] or ["key"]:
        build(model)
