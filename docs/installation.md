# Installation and package contents

Start with the source archive or Git checkout for the full project. It includes native code, Python tools, working examples, project skills, and benchmark evidence. The smaller native archive adds a ready-to-run executable for its labeled operating system and architecture. Its quick start is under `share/doc/fixed-dock/README.md`.

## Build the native engine

Install a C++20 compiler, CMake 3.20 or newer, and the Gemmi C++ headers. On macOS with Homebrew, run `brew install cmake gemmi`. If CMake needs help finding the headers, pass `-DGEMMI_INCLUDE_DIR=/path/to/include`, where the directory contains `gemmi/cif.hpp`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
build/fixed-dock --version
```

Optional targets include `fixed-dock-pose-terms` for the [pose selector](../benchmarks/results/transfer/README.md#reproduce-the-coefficient-fit) and score fitting, and `fixed-dock-parallel-refine` for the tested Apple Clang ARM64 refinement configuration. Enable the latter with `-DFIXED_DOCK_BUILD_PARALLEL_REFINE=ON` when configuring. `cmake --install build --prefix "$HOME/.local"` installs the native executable, library, documentation, two optional weight profiles and example inputs.

## Install the Python tools

Run from the source directory with Python 3.12. The same environment serves the input-conversion frontend, workflows, and benchmark scripts.

```sh
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements.txt
. build/.venv/bin/activate
python -m fixed_dock --help
```

The frontend looks for `build/fixed-dock` and then for `fixed-dock` on `PATH`. Use `--native /path/to/fixed-dock` to select a downloaded or separately built executable. P2Rank is external and required only for predicting an unknown pocket. Vina, Meeko, PoseBusters, and neural checkpoints are optional dependencies of specific comparison or diagnostic tools.

## Verify

```sh
python -m unittest discover -s benchmarks -p 'test_*.py'
python -m unittest discover -s tests -p 'test_*.py'
python benchmarks/run.py --engine fixed --case 3PTB --seeds 1 \
  --fixed build/fixed-dock --output build/benchmark-smoke
shasum -a 256 -c benchmarks/results/SHA256SUMS
```

The mixed-input tests use `build/fixed-dock` or `FIXED_DOCK_TEST_BINARY`. They exercise PDB conversion, multiple ligand formats, output mapping, and partial failures through the real executable.

## Build a native archive

Build in a separate directory with host-specific CPU tuning disabled for distribution to compatible machines. Use explicit deployment settings if building for an older OS. CPack creates a TGZ with the executable, library, README, example inputs, and a SHA-256 receipt alongside it. The archive uses the platform and architecture configured in CMake.

```sh
cmake -S . -B build-distribution -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_NATIVE=OFF
cmake --build build-distribution --parallel
cpack --config build-distribution/CPackConfig.cmake -B build-distribution/dist
```

The source release is a Git snapshot. Public release assets omit workstation artifacts, local caches, and external dataset downloads. Downloaded archive checksums can be verified with `shasum -a 256 -c SHA256SUMS`.
