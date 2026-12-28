"""Compile the standalone C++17 search kernel. Run with the inference Python."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def headers():
    try:
        import pybind11
    except ImportError:
        for directory in (
            "/opt/homebrew/include",
            "/usr/local/include",
            "/usr/include",
        ):
            if (Path(directory) / "pybind11" / "pybind11.h").is_file():
                return directory
        raise SystemExit(
            "Install pybind11 in the Python environment used to build Rill."
        )
    return pybind11.get_include()


def build(*, debug=False):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    lib = "_rill" + sysconfig.get_config_var("EXT_SUFFIX")
    opts = [
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-isystem",
        headers(),
        "-I" + sysconfig.get_path("include"),
    ]
    opts += ["-O1", "-g", "-D_GLIBCXX_ASSERTIONS"] if debug else ["-O3", "-DNDEBUG"]
    if sys.platform == "darwin":
        opts += ["-undefined", "dynamic_lookup"]
    with TemporaryDirectory(dir=HERE) as d:
        binary = Path(d) / lib
        subprocess.run(
            [*compiler, *opts, str(HERE / "native" / "module.cpp"), "-o", str(binary)],
            check=True,
        )
        binary.replace(HERE / lib)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    build(**vars(parser.parse_args()))
