"""Record a concise, non-identifying account of the three evaluation builds."""

import argparse
from pathlib import Path
import re

from research.tributary.kit import load, write, sha
from research.tributary.verify import check
from .receipt import FOLDER


def extract(folder):
    log = (folder / "build.log").read_text()
    for status in [
        "frozen/saros.tar: OK",
        "Build verified",
        "Saros scoring modules and coefficients verified",
    ]:
        check(status in log.splitlines(), "unverified prediction host")

    def one(pattern):
        items = re.findall(pattern, log, flags=re.MULTILINE)
        check(len(items) == 1, "missing or ambiguous worker property")
        return items[0]

    files = re.findall(
        r"^([a-f0-9]{64})  (isolated|docking/[^\s]+\.so)$", log, re.MULTILINE
    )
    hashes = {name: digest for digest, name in files}
    check(len(files) == len(hashes) == 7, "missing extension or launcher")
    return dict(
        python=one(r"^Python ([\d.]+)$"),
        compiler=one(r"^(cc \([^\n]+\) [\d.]+)$"),
        cpu=one(r"^model name\s*:\s*([a-zA-Z0-9 _().@-]+)$").strip(),
        launcher=hashes.pop("isolated"),
        libraries=hashes,
        build_log_hash=sha(folder / "build.log"),
    )


def confirm(record):
    replay = load(FOLDER / "replay.json")
    external = load(FOLDER / "external.json")
    check(set(record) == {"validation", "test", "external"}, "evaluation builds")
    for row in record.values():
        check(
            row["libraries"] == replay["libraries"]
            and row["launcher"] == external["submission"]["launcher"]
            and row["python"] == replay["environment"]["python"],
            "replay or evaluation binary changed",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("validation", "test", "external", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    result = {k: extract(getattr(args, k)) for k in ("validation", "test", "external")}
    confirm(result)
    write(args.output, result)
