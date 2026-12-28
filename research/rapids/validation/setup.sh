#!/usr/bin/env bash
# Ubuntu 24.04 x86-64. Use a fresh, disposable, CPU-only Linux worker.
set -euo pipefail
cd /work/frozen
test ! -e /opt/model
test ! -e /work/results
dir=research/tributary/validation
uv venv --python /usr/bin/python3 /opt/model
uv pip install --python /opt/model/bin/python --only-binary=:all: --require-hashes -r "$dir/infer-linux.lock"
/opt/model/bin/python -B -m docking.tributary.build
cc -std=c17 -Wall -Wextra -Werror -O2 research/rapids/validation/launcher.c -o isolated
chmod -R a-w /work/frozen
install -d -o nobody -g nogroup -m 0700 /work/results
sha256sum isolated docking/tributary/_rill*.so
cc --version | head -1
/opt/model/bin/python --version
head -1 /sys/fs/cgroup/cpuset.cpus.effective
grep -m1 'model name' /proc/cpuinfo
