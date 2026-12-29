"""Compile the Armillary CPU measurements in a local build directory."""

import sys
import sysconfig
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

from docking.tributary.build import headers


def build(module="meridian"):
    if module not in (
        "meridian",
        "asterism",
        "sextant",
        "gimbal",
        "parhelion",
        "penumbra",
        "oriel",
        "sundog",
        "libration",
        "frostline",
    ):
        raise ValueError("Unknown measurement")
    here = Path(__file__).resolve().parent
    target = here / ("_" + module + sysconfig.get_config_var("EXT_SUFFIX"))
    args = shlex.split(os.environ.get("CXX", "c++")) + [
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-ffp-contract=off",
        "-fvisibility=hidden",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-isystem",
        headers(),
        "-I" + sysconfig.get_path("include"),
    ]
    if sys.platform == "darwin":
        args += [
            "-undefined",
            "dynamic_lookup",
            "-Wl,-install_name,@rpath/" + target.name,
        ]
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        lib = Path(tmp) / target.name
        subprocess.run(
            [*args, str(here / (module + ".cpp")), "-o", str(lib)], check=True
        )
        lib.replace(target)


if __name__ == "__main__":
    build(*sys.argv[1:])
