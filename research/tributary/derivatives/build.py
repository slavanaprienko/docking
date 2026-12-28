"""Compile a diagnostic extension without rebuilding the fitted engine."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

from docking.tributary.build import HERE, headers


if __name__ == "__main__":
    src = Path(__file__).resolve().parent
    args = shlex.split(os.environ.get("CXX", "c++"))
    args += [
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-O3",
        "-DNDEBUG",
        "-fvisibility=hidden",
        "-isystem",
        headers(),
        "-I" + sysconfig.get_path("include"),
        "-I" + str(HERE / "native"),
    ]
    if sys.platform == "darwin":
        args += ["-undefined", "dynamic_lookup"]
    binary = src / ("_slopes" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([*args, str(src / "probe.cpp"), "-o", str(binary)], check=True)
