"""Compile the local interaction measurements for the CPU models."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from docking.tributary.build import headers


def build():
    here = Path(__file__).resolve().parent
    lib = "_grotto" + sysconfig.get_config_var("EXT_SUFFIX")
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
        subprocess.run([*args, str(here / "grotto.cpp"), "-o", str(binary)], check=True)
        binary.replace(here / lib)


if __name__ == "__main__":
    build()
