#!/usr/bin/env bash
# Export the fit and training diagnostics without packaged weights or validation results.
set -euo pipefail
if [ "$#" != 2 ]; then
    echo "Usage: bash research/rapids/export-training.sh REVISION OUTPUT.tar" >&2
    exit 2
fi
test ! -e "$2"
revision=$(git rev-parse --verify "$1^{commit}")
files=(
    docking/__init__.py
    docking/tributary/{__init__,build,chemistry,sampling,observables,output,eddy}.py
    docking/tributary/native
    docking/rapids/{__init__,__main__,jade,brim,cairn,ford,sluice,sounding,wick,build}.py
    docking/rapids/grotto.cpp
    research/tributary/{kit,training,sample,features,labels,physical,flint,eddy,diagnose,audit,compare}.py
    research/rapids/{study.sh,train-linux.lock,evidence/selection.json}
    research/rapids/{bounds,cairn,channel,course,cove,coverage,current,delta,fit,ford,grotto,loom}.py
    research/rapids/{parity,physical,retract,rotation,sounding,spate,strain,survey,wick}.py
)
git archive --format=tar --output="$2" "$revision" "${files[@]}"
