# Installation and package contents

Start with the source archive or Git checkout for the full project. It includes native code, Python tools, working examples, project skills, and benchmark evidence. The smaller native archive adds a ready-to-run executable for its labeled operating system and architecture. Its quick start is under `share/doc/fixed-dock/README.md`.

For NVIDIA GPUs, build the native refiner from source, install the Python tools, then follow the [CUDA setup and examples](../fixed_dock/gpu/README.md#use-your-own-structures). CPU users can skip PyTorch.

## Use the prebuilt Apple Silicon binaries

The [macOS arm64 download](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.10.0/fixed-dock-0.10.0-macos-arm64.tar.gz) targets Apple Silicon on macOS 14 or later. It includes the native search, pose archive exporter, template matcher and rigid adjustment library. Use the [three native examples](native-package.md) to run without Python.

For the CPU precision workflow, download both archives and `SHA256SUMS` from the [0.10.0 release](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.10.0). In a directory containing just the downloads, verify and unpack them. Copy the prebuilt files into the source tree where the Python tools look for them.

```sh
shasum -a 256 -c SHA256SUMS
tar -xzf fixed-dock-0.10.0-source.tar.gz
tar -xzf fixed-dock-0.10.0-macos-arm64.tar.gz
cd fixed-dock-0.10.0-source
mkdir -p build
cp ../fixed-dock-0.10.0-macos-arm64/bin/fixed-dock* build/
cp ../fixed-dock-0.10.0-macos-arm64/lib/libfixed-dock-*.dylib build/
build/fixed-dock --version
```

Continue with [the Python installation](#install-the-python-tools) and run [the six-ligand example](../README.md#install-and-run). The source archive supplies the Python commands and trained models. The macOS package is a local build without Apple notarization. If system policy blocks it, [compile from source](#build-the-native-engine).

## Build the native engine

Install a C++20 compiler, CMake 3.20 or newer, and the Gemmi C++ headers. On macOS with Homebrew, run `brew install cmake gemmi`. If CMake needs help finding the headers, pass `-DGEMMI_INCLUDE_DIR=/path/to/include`, where the directory contains `gemmi/cif.hpp`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFIXED_DOCK_BUILD_POSE_REFINER=ON -DFIXED_DOCK_BUILD_TESTS=ON
cmake --build build --parallel
build/fixed-dock --version
```

The first switch builds the `fixed-dock-rigid` library and `fixed-dock-pose-archive` for [pose refinement](workflows.md#spend-more-cpu-time-on-pose-accuracy) and [co-crystal workflows](preparation.md). To build just the archive exporter, use `-DFIXED_DOCK_BUILD_POSE_ARCHIVE=ON` instead. The second switch enables native regression tests. Ordinary docking and the built-in ranker need neither switch.

- `cmake --build build --target fixed-dock-pose-terms` builds the feature exporter for [coefficient fitting](../benchmarks/results/transfer/README.md#reproduce-the-coefficient-fit).
- Configure with `-DFIXED_DOCK_BUILD_PARALLEL_REFINE=ON` for the additional Apple Clang ARM64 refinement executable.
- `cmake --install build --prefix "$HOME/.local"` installs the native executables, template library, documentation, two energy profiles, the pose ranker and example inputs.

## Install the Python tools

Run from the source directory with Python 3.12. The same environment serves the input-conversion frontend, workflows, and benchmark scripts.

```sh
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements.txt
. build/.venv/bin/activate
python -m fixed_dock --help
```

The frontend looks for `build/fixed-dock` and then for `fixed-dock` on `PATH`. Use `--native /path/to/fixed-dock` to select a downloaded or separately built executable. P2Rank is external and required only for predicting an unknown pocket. Vina, Meeko, PoseBusters, and neural checkpoints are optional dependencies of specific comparison or diagnostic tools.

[Optional preparation tools](preparation.md#install-the-optional-analysis-environment) use a separate chemistry environment for Open Babel, Dimorphite-DL, PLIP, ProLIF, PDB2PQR and PROPKA. The [OpenMM example](../benchmarks/receptor_relaxation/README.md) uses PDBFixer and OpenMM. Ordinary scoring, the pose ranker and the distance report work without those extras. [Training the pose ranker](../benchmarks/pose_ranking/README.md) requires additional packages only for training.

## Verify

The commands below assume a source build with the two switches above. For prebuilt binaries, skip CTest. The remaining checks use the Python environment you activated.

```sh
ctest --test-dir build --output-on-failure
python -m unittest discover -s benchmarks -p 'test_*.py'
python -m unittest discover -s benchmarks/pose_ranking -p 'test_*.py'
python -m unittest discover -s tests -p 'test_*.py'
python -m unittest discover -s fixed_dock/refine -t . -p 'test_*.py'
python -m benchmarks.pose_refinement.physics.refit
python benchmarks/results/precision09/check.py
python benchmarks/results/precision09/intervals.py
python benchmarks/results/precision09/aligned/check.py check
python benchmarks/run.py --engine fixed --case 3PTB --seeds 1 \
  --fixed build/fixed-dock --output build/benchmark-smoke
shasum -a 256 -c benchmarks/results/SHA256SUMS
```

The history and archive tests use `build/fixed-dock-pose-archive` or `FIXED_DOCK_ARCHIVE_BINARY`. The mixed-input tests use `build/fixed-dock` or `FIXED_DOCK_TEST_BINARY`. They exercise PDB conversion, multiple ligand formats, output mapping, and partial failures through the real executable.

## Build a native archive

Build in a separate directory with host-specific CPU tuning disabled for distribution to compatible machines. Use explicit deployment settings if building for an older OS. For native packaging, make Python 3 available on `PATH`. A CPack post-build step clears local account names, ownership and extended file metadata from the TGZ before hashing it. Ordinary builds need no Python packaging step. CPack creates a TGZ with the executable, library, README, example inputs, and a SHA-256 receipt alongside it. The archive uses the platform and architecture configured in CMake.

```sh
cmake -S . -B build-distribution -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_NATIVE=OFF \
  -DFIXED_DOCK_BUILD_POSE_REFINER=ON
cmake --build build-distribution --parallel
cpack --config build-distribution/CPackConfig.cmake -B build-distribution/dist
```

The source release is a Git snapshot. Public release assets omit workstation artifacts, local caches, and external dataset downloads. Downloaded archive checksums can be verified with `shasum -a 256 -c SHA256SUMS`.
