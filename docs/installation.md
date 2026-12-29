# Installation

Use CPython 3.12. Each full download includes the six CPU extensions for Saros, Truss and Jade, the Docking source, fitted weights, examples, benchmark tables, four native binaries and [Reduce](../third_party/README.md) for Leyden. The smaller `docking-native` packages contain the standalone C++ tools only.

For Saros, Truss or Jade, [install the full package](#use-a-prebuilt-cpu-package) or [build the CPU extensions](#build-the-box-only-cpu-engines-from-source). Plumbline and Trim have a [separate Python environment](#install-the-python-tools) because they use an earlier RDKit release. GPU users can go to [Mooring](#set-up-cuda-for-mooring).

## Use a prebuilt CPU package

Choose one package and download [SHA256SUMS](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/SHA256SUMS).

| Platform | Complete download | Requirements |
|---|---|---|
| Linux x86-64 | [docking-0.22.0-Linux-x86_64.tar.gz](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-Linux-x86_64.tar.gz) | Tested on Ubuntu 24.04. Use Ubuntu 24.04 or a distribution with compatible glibc and libstdc++ libraries. On older systems, build from source. |
| macOS on Apple Silicon | [docking-0.22.0-Darwin-arm64.tar.gz](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-Darwin-arm64.tar.gz) | macOS 14 or later. Apple has not notarized this build. |

The [Plumbline results](../benchmarks/plumbline/RESULTS.md) and [Trim results](../benchmarks/trim/COMPARISON.md) record the hardware and settings used in each study. The Trim study used the 0.17 release. Compiler, dependency and processor differences can affect candidate generation.

In the download directory, verify the file that matches your machine and unpack it.

```sh
package="docking-0.22.0-$(uname -s)-$(uname -m)"
grep -F "  $package.tar.gz" SHA256SUMS | shasum -a 256 -c - &&
  tar -xzf "$package.tar.gz" &&
  cd "$package"
```

On Linux, `sha256sum -c -` also works in place of `shasum -a 256 -c -`. If your system lacks a required library or blocks a downloaded binary, use the source build.

### Install the box-only CPU engines

The prebuilt modules target CPython 3.12. The Saros requirements install the shared packages for Truss and Jade plus SciPy for Saros. Start in the unpacked package directory.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/saros/requirements.txt
python -m pip check
./bin/docking --version
./bin/docking saros examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf
```

The [Saros example](../examples/README.md#saros) writes one 3D pose. The same environment runs [Truss](workflows.md#truss-cpu-docking) and [Jade](workflows.md#jade-cpu-docking). Jade can also write a JSON score breakdown. To switch to another engine’s environment, run `deactivate` first.

## Build the box-only CPU engines from source

Saros, Truss and Jade share the Rill search extension. Truss adds three scoring extensions. Saros uses all four plus two more for contact forces and the orientation of aromatic rings and carbonyl groups. Install CPython 3.12 with development headers and a C++17 compiler. These commands work from the repository root or the extracted [source archive](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-source.tar.gz). All three build without CMake or Reduce.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/saros/requirements.txt
python -m docking.tributary.build
python -m docking.keystone.build key skin trellis
python -m docking.saros.build
./bin/docking saros --help
./bin/docking truss --help
./bin/docking jade --help
```

Run the [Saros example](workflows.md#saros-cpu-docking) in the same environment. For Truss, omit the Saros build. For Jade alone, build only `docking.tributary`. For the exact source and weights evaluated in each study, see the [Saros](../research/armillary/REPRODUCE.md), [Truss](../research/keystone/REPRODUCE.md) and [Jade](../research/rapids/REPRODUCE.md) reproduction guides. The frozen archives each contain a single standalone command. Use the full downloads for `./bin/docking`.

## Build the native engine

For a source build, unpack the [0.22.0 source](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-source.tar.gz) or clone the release.

```sh
git clone --branch v0.22.0 --depth 1 https://github.com/slavanaprienko/docking.git
cd docking
```

Install a C++20 compiler, CMake 3.20 or newer, and the Gemmi C++ headers. On macOS with Homebrew, run `brew install cmake gemmi`. If CMake needs help finding the headers, pass `-DGEMMI_INCLUDE_DIR=/path/to/include`, where the directory contains `gemmi/cif.hpp`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DDOCKING_BUILD_POSE_REFINER=ON -DDOCKING_BUILD_TESTS=ON
cmake --build build --parallel
build/docking --version
```

The first switch builds the `docking-rigid` library and `docking-pose-archive`. Plumbline and Trim use both artifacts. Mooring uses the library, and [co-crystal workflows](preparation.md) use the archive exporter. To build just the archive exporter, use `-DDOCKING_BUILD_POSE_ARCHIVE=ON` instead. The second switch enables native regression tests. Ordinary docking and the built-in ranker need neither switch.

- `cmake --build build --target docking-pose-terms` builds the feature exporter for [coefficient fitting](../benchmarks/results/transfer/README.md#reproduce-the-coefficient-fit).
- Configure with `-DDOCKING_BUILD_PARALLEL_REFINE=ON` for the additional Apple Clang ARM64 refinement executable.
- `cmake --install build --prefix "$HOME/.local"` installs the native executables, template library, documentation, two energy profiles, the pose ranker and example inputs.

## Build Reduce for Leyden

Skip this step for the complete CPU downloads. For a source checkout, build the standalone Reduce executable if you plan to use Leyden. The charge table comes with the source. All other profiles work without Reduce.

```sh
git clone https://github.com/rlabduke/reduce.git build/reduce-source
git -C build/reduce-source checkout --detach 6749e64de95fd37bc552014c03a0ababba8a8ef3
cmake -S build/reduce-source -B build/reduce-compile \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_PythonInterp=ON
cmake --build build/reduce-compile --target reduce --parallel
cp build/reduce-compile/reduce_src/reduce build/reduce
```

To use a separate executable, pass `--reduce /path/to/reduce` or set `DOCKING_REDUCE`. Leyden checks the command option first, then the environment variable, then `build/reduce`, then `reduce` on `PATH`. Changes to Reduce can change hydrogen positions. [Versions, source and licenses](../third_party/README.md)

## Install the Python tools

Use this environment for Plumbline, Trim and the older CPU tools. Their requirements install Gemmi, NumPy, RDKit, SciPy and threadpoolctl. Plumbline reads the fitted equations in `benchmarks/plumbline/weights/`. Leyden also reads the [calibration file](../benchmarks/plumbline/galvani/evidence/models.json). Trim reads the packaged tree and neural models in `benchmarks/weights/refinement/`.

```sh
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements-cpu.txt
. build/.venv/bin/activate
python -m pip check
./bin/docking --version
build/docking --version
./bin/docking profiles
./bin/docking plumbline --help
./bin/docking cpu --help
```

To invoke `docking` from another directory, add the checkout’s `bin` directory to your `PATH` with `export PATH="$PWD/bin:$PATH"` while at the checkout root.

Run `./bin/docking cpu --help` for profiles and site options. [Try a six-molecule library](workflows.md#trim-cpu-docking) or see [how each profile ranks poses](../docking/refine/README.md).

The native frontend looks for `build/docking` and then for `docking` on `PATH`. Use `--native /path/to/docking` with `python -m docking.native` to override it. The CPU refinement library and archive exporter can be selected with `--refinement-library` and `--archive-binary`. P2Rank is external and required only for predicting an unknown pocket. Vina, Meeko and PoseBusters are optional dependencies of specific comparison or diagnostic tools.

[Optional preparation tools](preparation.md#install-the-optional-analysis-environment) use a separate chemistry environment for Open Babel, Dimorphite-DL, PLIP, ProLIF, PDB2PQR and PROPKA. The [OpenMM example](../benchmarks/receptor_relaxation/README.md) uses PDBFixer and OpenMM. Ordinary scoring, the pose ranker and the distance report work without those extras. [Training the pose ranker](../benchmarks/pose_ranking/README.md) requires additional packages only for training.

## Set up CUDA for Mooring

Create a GPU environment with the shared chemistry requirements and CUDA-enabled PyTorch. This keeps the verified CPU and GPU dependency versions available in separate environments. The earlier GPU research ran on Linux on an NVIDIA H100 with PyTorch 2.8.0 built for CUDA 12.8. Use a PyTorch build compatible with your GPU and installed driver. For the tested PyTorch environment:

```sh
python3.12 -m venv build/.venv-gpu
. build/.venv-gpu/bin/activate
python -m pip install -r benchmarks/requirements.txt
python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
./bin/docking gpu --help
```

The trained models are supplied under `benchmarks/weights/`. See the [GPU guide](../docking/gpu/README.md) for the site input, options and outputs.

## Run your first docking

[Try the three box-only CPU engines](workflows.md#saros-cpu-docking) on the same receptor, query and box. [Dock one molecule with Plumbline](workflows.md#plumbline-cpu-docking) and inspect the winning terms. The [Trim CPU](workflows.md#trim-cpu-docking) and [Mooring GPU](workflows.md#mooring-gpu-docking) examples use six small molecules and a bundled trypsin structure. You can also [prepare your own pocket](preparation.md).

## Verify

In the Saros, box-only CPU environment, check the Headwaters studies and the release tables. The arithmetic checks require no molecular data. The study tests also need [training dependencies](../research/tributary/requirements.txt).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.armillary.audit
python -m research.armillary.receipt
python -m research.armillary.publication --check
python -m research.armillary.release
python -m research.armillary.external.tables --check
python -m research.keystone.audit
python -m research.keystone.verify
python -m research.keystone.publication --check
python -m research.tributary.verify
python -m research.rapids.verify
python -m research.rapids.publication --check
python -m pip install -r research/tributary/requirements.txt
python -m unittest discover -s tests -p 'test_saros*.py'
python -m unittest discover -s tests -p 'test_armillary*.py'
python -m unittest discover -s tests -p 'test_keystone*.py'
python -m unittest discover -s tests -p 'test_rapids*.py'
python -m unittest discover -s tests -p 'test_tributary*.py'
```

For the older tools, use the Plumbline and Trim environment. For a source build, enable both CMake switches above. Skip CTest with prebuilt binaries.

```sh
ctest --test-dir build --output-on-failure
python -m unittest discover -s benchmarks/trim -t .
python -m unittest benchmarks.box.test_clock benchmarks.box.test_audit
python -m benchmarks.plumbline.report --check
python -m benchmarks.plumbline.publication --check
python -m benchmarks.plumbline.galvani.comparison --check
python -m unittest discover -s docking/plumbline -t .
python -m unittest discover -s benchmarks/plumbline -t .
./bin/docking profiles --all
python -m unittest discover -s tests -p 'test_*.py'
python -m unittest discover -s docking/refine -t . -p 'test_*.py'
```

To verify the historical Trim tables, run `python -m benchmarks.trim --check` in a clean checkout of `v0.17.0`. The verifier compares the source tree with the exact code used for those measurements. Later releases have a different source digest. See [how to check the release separately](../benchmarks/plumbline/PROTOCOL.md#verify-the-trim-baseline).

For training, custom checkpoint experiments and parity tests against PyTorch and LightGBM, create a separate environment from the repository root. Some older research scripts need additional datasets.

```sh
python3.12 -m venv build/research
. build/research/bin/activate
python -m pip install -r benchmarks/requirements-research.txt
python -m unittest docking.refine.test_tiller docking.refine.test_profiles
python -m unittest discover -s benchmarks -p 'test_*.py'
python -m unittest discover -s benchmarks/pose_ranking -p 'test_*.py'
python -m benchmarks.pose_refinement.physics.refit
python -m benchmarks.leaderboard --check
python benchmarks/independent/check.py
python benchmarks/results/precision09/check.py
python benchmarks/results/precision09/intervals.py
python benchmarks/results/precision09/aligned/check.py check
python benchmarks/run.py --engine fixed --case 3PTB --seeds 1 \
  --fixed build/docking --output build/benchmark-smoke
shasum -a 256 -c benchmarks/results/SHA256SUMS
```

The history and archive tests use `build/docking-pose-archive` or `DOCKING_ARCHIVE_BINARY`. The mixed-input tests use `build/docking` or `DOCKING_TEST_BINARY`. They exercise PDB conversion, multiple ligand formats, output mapping, and partial failures through the real executable.

## Build a native archive

Build in a separate directory with host-specific CPU tuning disabled for distribution to compatible machines. Use explicit deployment settings if building for an older OS. For native packaging, make Python 3 available on `PATH`. A CPack post-build step clears local account names, ownership and extended file metadata from the TGZ before hashing it. Ordinary builds need no Python packaging step. CPack creates a TGZ with the executable, library, README, example inputs, and a SHA-256 receipt alongside it. The archive uses the platform and architecture configured in CMake.

```sh
cmake -S . -B build-distribution -DCMAKE_BUILD_TYPE=Release -DDOCKING_NATIVE=OFF \
  -DDOCKING_BUILD_POSE_REFINER=ON
cmake --build build-distribution --parallel
cpack --config build-distribution/CPackConfig.cmake -B build-distribution/dist
```

## Build a combined CPU archive

The [release](https://github.com/slavanaprienko/docking/releases/tag/v0.22.0) also provides small native-only downloads for the [standalone C++ examples](native-package.md). For a complete CPU download, the packaging tool combines the corresponding native archive and a Git snapshot. It checks the platform headers and version, compares the three packaged native models and installs the Docking binaries and Reduce under `build/`. Run these commands at the release tag after building the native archive and [Reduce](#build-reduce-for-leyden) for the same platform. The published macOS builds set `MACOSX_DEPLOYMENT_TARGET=14.0` before configuring both projects.

```sh
dist=build-distribution/dist
git archive --format=tar.gz --prefix=docking-0.22.0-source/ \
  -o "$dist/docking-0.22.0-source.tar.gz" v0.22.0
python3 cmake/bundle.py "$dist/docking-0.22.0-source.tar.gz" \
  "$dist/docking-native-0.22.0-$(uname -s)-$(uname -m).tar.gz" "$dist" \
  --reduce build/reduce --jade-extension docking/tributary/_rill.cpython-312-*.so \
  --truss-extensions docking/keystone --saros-extensions docking/saros
```

[Build all six extensions](#build-the-box-only-cpu-engines-from-source) for the target platform before creating the archive. On macOS, set `MACOSX_DEPLOYMENT_TARGET=14.0` before building. To remove local build paths from each library’s install name, run the following before packaging.

```sh
for lib in docking/tributary/_rill.cpython-312-darwin.so \
           docking/keystone/_key.cpython-312-darwin.so \
           docking/keystone/_skin.cpython-312-darwin.so \
           docking/keystone/_trellis.cpython-312-darwin.so \
           docking/saros/_libration.cpython-312-darwin.so \
           docking/saros/_sundog.cpython-312-darwin.so
do
  install_name_tool -id "@rpath/$(basename "$lib")" "$lib"
  codesign --force --sign - "$lib"
  codesign --verify "$lib"
done
```
