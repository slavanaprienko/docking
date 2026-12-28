"""Build the surface experiment independently of the search binary."""

from pathlib import Path
import shlex
import os
import subprocess
import sys
import sysconfig

from docking.tributary.build import headers


if __name__ == "__main__":
    here = Path(__file__).absolute().parent
    lib = here / ("_facet" + sysconfig.get_config_var("EXT_SUFFIX"))
    cmd = shlex.split(os.environ.get("CXX", "c++")) + [
        "-O3",
        "-std=c++17",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-isystem",
        headers(),
        "-I" + sysconfig.get_path("include"),
    ]
    if sys.platform == "darwin":
        cmd += ["-undefined", "dynamic_lookup"]
    subprocess.run([*cmd, str(here / "patch.cpp"), "-o", str(lib)], check=True)
