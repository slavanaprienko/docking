"""External panels. Only the three anonymous input files reach each invocation."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

NAMES = ("protein.pdb", "query.sdf", "box.json")
COMMAND = "/work/frozen/isolated"
WORKERS = 12
TIMEOUT = 300
COUNT = 2934


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def cache(path):
    return ZipFile(path)


def inputs(source, names, dest):
    if len(names) != 3:
        raise ValueError("Expected exactly three files")
    dest.mkdir()
    for attr, h in zip(NAMES, names, strict=True):
        data = source.read(h)
        if hashlib.sha256(data).hexdigest() != h:
            raise ValueError("Changed input")
        (dest / attr).write_bytes(data)


def trial(job):
    packet, out, i, entries = job
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        source = root / "input"
        inputs(cache(packet), entries, source)
        pose = root / "output.sdf"
        command = [COMMAND, *(str(source / f) for f in NAMES), str(pose)]
        start = monotonic()
        # The launcher execs Python directly. It does not leave a shell or children.
        try:
            result = subprocess.run(
                command,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=TIMEOUT,
                check=False,
            )
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = None
        seconds = monotonic() - start
        sha = None
        if code is None:
            status = "timeout"
        elif code:
            status = "error"
        elif pose.is_symlink() or not pose.is_file() or not pose.stat().st_size:
            status = "no_output"
        else:
            status = "ok"
            raw = pose.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            with (out / "predictions" / f"{i}.sdf").open("xb") as stream:
                stream.write(raw)
        return dict(number=i, code=code, status=status, seconds=seconds, sha256=sha)


def run(packet, output, expected):
    if os.geteuid() == 0 or packet.is_symlink() or digest(packet) != expected:
        raise ValueError("Use an unprivileged worker and an authenticated packet")
    with ZipFile(packet) as source:
        cases = json.loads(source.read("cases.json"))
        roster = {v for case in cases for v in case} | {"cases.json"}
        if len(cases) != COUNT or sorted(source.namelist()) != sorted(roster):
            raise ValueError("Unexpected files or cases")
    subprocess.run(
        [COMMAND, "--probe", str(packet.resolve())], check=True, cwd="/work/frozen"
    )
    output.mkdir(exist_ok=False)
    (output / "predictions").mkdir()
    jobs = [(packet, output, i, h) for i, h in enumerate(cases)]
    status = Counter()
    start = monotonic()
    with (
        ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn")) as pool,
        (output / "calls.jsonl").open("x") as stream,
    ):
        for j, item in enumerate(pool.map(trial, jobs), 1):
            status[item["status"]] += 1
            stream.write(json.dumps(item, sort_keys=True) + "\n")
            if j % 100 == 0:
                stream.flush()
                print(j, dict(status), round(monotonic() - start, 1), flush=True)
    manifest = dict(
        packet=expected,
        command=COMMAND,
        launcher=digest(COMMAND),
        runner=digest(__file__),
        workers=WORKERS,
        timeout=TIMEOUT,
        cases=len(jobs),
        status=status,
        calls=digest(output / "calls.jsonl"),
        wall_seconds=monotonic() - start,
    )
    with (output / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
    print(len(jobs), dict(status), "finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sha256")
    a = p.parse_args()
    run(a.packet, a.output, a.sha256)
