#!/usr/bin/env bash
# Provision the pinned CPU comparators and stable Trim release on Linux x86-64.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 PREFIX [BUILD_JOBS] [--comparators-only --release DIR --python FILE]" >&2
    exit 2
fi
test "$(uname -s)" = Linux
test "$(uname -m)" = x86_64
prefix=$(mkdir -p "$1" && cd "$1" && pwd)
shift
jobs=4
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    jobs=$1
    shift
fi
tools="$prefix/tools"
assets="$prefix/assets"
release="$prefix/release"
python=""
comparators_only=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --comparators-only) comparators_only=1; shift ;;
        --release) release=$(cd "$2" && pwd); shift 2 ;;
        --python) python=$2; shift 2 ;;
        *) echo "Unknown bootstrap option: $1" >&2; exit 2 ;;
    esac
done
if [[ $comparators_only = 1 ]]; then
    test -f "$release/CMakeLists.txt"
    grep -q 'project(docking VERSION 0.14.0 ' "$release/CMakeLists.txt"
    test -x "$python"
fi
mkdir -p "$tools" "$assets"

if [[ $(id -u) = 0 ]] && { ! command -v g++ >/dev/null || ! command -v cmake >/dev/null || \
        ! test -f /usr/include/boost/version.hpp || ! test -f /usr/lib/x86_64-linux-gnu/libboost_program_options.so; }; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends ca-certificates curl git build-essential cmake \
        libboost-system-dev libboost-thread-dev libboost-serialization-dev libboost-filesystem-dev \
        libboost-program-options-dev libboost-chrono-dev libboost-atomic-dev libboost-date-time-dev
fi
for command in curl git g++ cmake make sha256sum; do
    command -v "$command" >/dev/null
done

fetch() {
    local url=$1 path=$2 sha=$3
    if [[ -f "$path" ]]; then
        printf '%s  %s\n' "$sha" "$path" | sha256sum -c -
        return
    fi
    curl -fL --retry 5 --retry-all-errors --retry-delay 2 --connect-timeout 20 -C - -o "$path.part" "$url"
    printf '%s  %s\n' "$sha" "$path.part" | sha256sum -c -
    mv "$path.part" "$path"
}

# Pinned official release assets. Reuse a verified cached download.
fetch https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64 \
    "$assets/vina-1.2.7" f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644
fetch https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static \
    "$assets/gnina-1.3.3" 3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172
qvina_revision=0d064d4760f231ca8acec22e3cea63daa25879de
fetch "https://codeload.github.com/QVina/qvina/tar.gz/$qvina_revision" \
    "$assets/qvina-source.tar.gz" c59148597047304f71a38d79808326eabd27bf638cebe1cbb90cfadef4147748
chmod +x "$assets/vina-1.2.7" "$assets/gnina-1.3.3"
ln -sfn "$assets/vina-1.2.7" "$tools/vina"

# Same QuickVina 2.1 revision and prior audited portability change (unused
# legacy Boost header), with optimized C++14.
if [[ ! -x "$tools/qvina2" ]]; then
    mkdir -p "$prefix/qvina-source"
    tar -xzf "$assets/qvina-source.tar.gz" -C "$prefix/qvina-source"
    qsource="$prefix/qvina-source/qvina-$qvina_revision"
    sed -i '\|#include <boost/filesystem/convenience.hpp>|d' "$qsource/src/main/main.cpp"
    make -C "$qsource" -j"$jobs" vina \
        CC="g++ -std=c++14 -O3 -DNDEBUG -DBOOST_TIMER_ENABLE_DEPRECATED -pthread -I/usr/include" \
        LIBS="-lboost_program_options -lboost_filesystem -lboost_serialization -lboost_thread -lboost_chrono -lboost_atomic -lboost_date_time -lboost_system"
    cp "$qsource/vina" "$tools/qvina2"
fi

# Keep the conda-forge smina/Open Babel runtime isolated from Trim Python.
if command -v micromamba >/dev/null; then
    mamba=$(command -v micromamba)
elif [[ -x "$prefix/micromamba" ]]; then
    mamba="$prefix/micromamba"
else
    curl -fL --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/latest -o "$assets/micromamba.tar.bz2"
    tar -xjf "$assets/micromamba.tar.bz2" -C "$prefix" --strip-components=1 bin/micromamba
    mamba="$prefix/micromamba"
fi
export MAMBA_ROOT_PREFIX="$prefix/mamba"
if [[ ! -x "$prefix/comparators/bin/smina" || ! -x "$prefix/comparators/bin/obabel" ]]; then
    "$mamba" create -y -p "$prefix/comparators" -c conda-forge --strict-channel-priority \
        smina=2020.12.10 openbabel=3.1.1
fi
if [[ -z "$python" && ! -x "$prefix/python/bin/python" ]]; then
    "$mamba" create -y -p "$prefix/python" -c conda-forge --strict-channel-priority python=3.12 pip
fi
python=${python:-"$prefix/python/bin/python"}
cat >"$tools/smina" <<EOF
#!/usr/bin/env bash
exec "$prefix/comparators/bin/smina" "\$@"
EOF
chmod +x "$tools/smina"
# Reuse the worker's Open Babel 3.1.1 when already installed.
if command -v obabel >/dev/null && obabel -V 2>&1 | grep -q 'Open Babel 3.1.1'; then
    ln -sfn "$(command -v obabel)" "$tools/obabel"
else
    ln -sfn "$prefix/comparators/bin/obabel" "$tools/obabel"
fi

# The GNINA release needs CUDA runtime libraries to load even with --no_gpu.
# These are the versions used in the previous CPU campaign.
if [[ ! -f "$prefix/cuda/.installed" ]]; then
    "$python" -m pip install --no-deps --target "$prefix/cuda" \
        nvidia-cublas-cu12==12.8.4.1 nvidia-cuda-runtime-cu12==12.8.90 \
        nvidia-cudnn-cu12==9.10.2.21 nvidia-cufft-cu12==11.3.3.83 \
        nvidia-cusolver-cu12==11.7.3.90 nvidia-cusparse-cu12==12.5.8.93 \
        nvidia-nvjitlink-cu12==12.8.93
    touch "$prefix/cuda/.installed"
fi
cat >"$tools/gnina" <<EOF
#!/usr/bin/env bash
set -e
libs=
for dir in "$prefix"/cuda/nvidia/*/lib; do
    libs="\${libs:+\$libs:}\$dir"
done
export LD_LIBRARY_PATH="\$libs\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=""
exec "$assets/gnina-1.3.3" "\$@"
EOF
chmod +x "$tools/gnina"

# Stable public release, independent of the research checkout.
if [[ $comparators_only = 0 ]]; then
    if [[ ! -d "$release/.git" ]]; then
        git clone --depth 1 --branch v0.14.0 https://github.com/slavanaprienko/docking.git "$release"
    fi
    "$python" -m pip install -r "$release/benchmarks/requirements.txt"
    # The historical Meeko release works in the benchmark's Python 3.12
    # environment, although its package metadata predates that interpreter.
    "$python" -m pip install --ignore-requires-python meeko==0.6.1
    if [[ ! -f "$prefix/gemmi/include/gemmi/cif.hpp" ]]; then
        git clone --depth 1 --branch v0.7.5 https://github.com/project-gemmi/gemmi.git "$prefix/gemmi"
    fi
    cmake -S "$release" -B "$release/build" -DCMAKE_BUILD_TYPE=Release \
        -DGEMMI_INCLUDE_DIR="$prefix/gemmi/include" -DDOCKING_BUILD_POSE_REFINER=ON
    cmake --build "$release/build" --parallel "$jobs" --target docking docking-pose-archive docking-rigid
fi
if [[ -e "$release/.git" ]]; then
    test "$(git -C "$release" rev-parse HEAD)" = 67c435870dad81fef734f174d783c0d41e127e05
    git -C "$release" diff --quiet HEAD --
fi

# Collect actual version and binary receipts before any timed call.
mkdir -p "$prefix/versions"
"$tools/vina" --version >"$prefix/versions/vina.txt" 2>&1
"$tools/qvina2" --version >"$prefix/versions/qvina2.txt" 2>&1
"$tools/smina" --version >"$prefix/versions/smina.txt" 2>&1
"$tools/gnina" --version >"$prefix/versions/gnina.txt" 2>&1
"$tools/obabel" -V >"$prefix/versions/obabel.txt" 2>&1
if [[ $comparators_only = 0 ]]; then
    "$release/build/docking" --version >"$prefix/versions/trim.txt" 2>&1
fi
"$python" -m pip freeze >"$prefix/versions/python.txt"
"$mamba" list -p "$prefix/comparators" --explicit >"$prefix/versions/conda.txt"
"$python" - "$prefix" "$release" "$comparators_only" <<'PY'
import hashlib
import json
from pathlib import Path
import platform
import sys

root = Path(sys.argv[1])
release = Path(sys.argv[2])
comparators_only = bool(int(sys.argv[3]))
paths = [root / "assets" / name for name in ("vina-1.2.7", "gnina-1.3.3", "qvina-source.tar.gz")]
paths += [root / "tools" / name for name in ("vina", "qvina2", "smina", "gnina", "obabel")]
if not comparators_only:
    paths += [release / "build" / name for name in ("docking", "docking-pose-archive", "libdocking-rigid.so")]
paths += [root / "comparators/bin/smina"]
digests = {}
for path in paths:
    with path.open("rb") as stream:
        digests[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
receipt = dict(os=platform.platform(), python=platform.python_version(),
               release_commit="67c435870dad81fef734f174d783c0d41e127e05", sha256=digests,
               comparators_only=comparators_only, release=str(release),
               versions={path.stem: path.read_text() for path in (root / "versions").glob("*.txt")})
(root / "bootstrap.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY

echo "Ready: $python -- tools $tools -- stable Trim $release"
