#!/usr/bin/env bash
# Ubuntu 24.04 x86-64. Use a fresh, disposable, CPU-only Linux worker.
set -euo pipefail
cd /work/frozen
test ! -e /opt/model
test ! -e /work/results
dir=research/armillary/validation
uv venv --python /usr/bin/python3 /opt/model
uv pip install --python /opt/model/bin/python --only-binary=:all: --require-hashes -r "$dir/infer-linux.lock"
uv pip check --python /opt/model/bin/python
/opt/model/bin/python -B -m docking.tributary.build
/opt/model/bin/python -B -m docking.keystone.build key skin trellis
/opt/model/bin/python -B -m docking.saros.build
cc -std=c17 -Wall -Wextra -Werror -O2 research/armillary/validation/launcher.c -o isolated
# Confirm that the inference environment can import the complete command and
# read all coefficients before a worker receives any molecular input.
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/opt/model/bin:/usr/bin:/bin LANG=C.UTF-8 OPENBLAS_NUM_THREADS=1 \
    /opt/model/bin/python -B - <<'PYTHON'
import json
from pathlib import Path
from docking.saros import model

data = json.loads(Path("docking/saros/model.json").read_bytes())
model.weights(data)
model.vector(data["motion"], 1944)
model.vector(data["base"]["force"], 306)
model.vector(list(data["base"]["energy"].values()), 609)
print("Saros scoring modules and coefficients verified")
PYTHON
chmod -R a-w /work/frozen
install -d -o nobody -g nogroup -m 0700 /work/results
sha256sum isolated docking/tributary/_rill*.so docking/keystone/_*.so docking/saros/_*.so
cc --version | head -1
/opt/model/bin/python --version
grep -m1 'Cpus_allowed_list' /proc/self/status
grep -m1 'model name' /proc/cpuinfo
