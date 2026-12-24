"""Keep a single native search process for one prepared receptor and library."""

import os
import selectors
import struct
import subprocess
import time

from benchmarks.pose_ranking import archive

# The worker accepts up to 512 prepared atoms and 1728 poses. Leave room
# for the header, atom names and ranking section. Validate the archive again
# in the same reader used by the one-off CLI before exposing any arrays.
_MAX_RESPONSE = 32 * 1024**2
_REPLY = struct.Struct("<II")


def _transfer(pipe, data, *, writing, command, deadline, timeout):
    event = selectors.EVENT_WRITE if writing else selectors.EVENT_READ
    remaining = memoryview(data)
    with selectors.DefaultSelector() as connections:
        connections.register(pipe, event)
        while remaining:
            wait = deadline - time.monotonic()
            if wait <= 0 or not connections.select(wait):
                raise subprocess.TimeoutExpired(command, timeout)
            if writing:
                n = os.write(pipe.fileno(), remaining[:4096])
            else:
                n = pipe.readinto(remaining)
            if n is None:
                continue
            if not n:
                raise EOFError("Native archive process closed a pipe")
            remaining = remaining[n:]


class LibrarySearch:
    """A sequence of requests with one timeout and seed per ligand.

    Unsupported exporters transparently retain the single-process-per-ligand
    protocol. A failed or timed-out stream is never used for another request.
    """

    def __init__(self, binary, receptor, center, size, *, chain, ranker, threads, seed, timeout, budget="full",
                 pocket_triplets=False, site_field=None, site_strength=1.6, site_extra=False):
        self.args = binary, receptor, center, size
        self.kwargs = dict(chain=chain, ranker=ranker, threads=threads, seed=seed, timeout=timeout)
        self.box = archive._box(center, size)
        self.command = [
            os.fspath(binary), "--worker", "--receptor", os.fspath(receptor), "--chain", chain,
            "--center", *map(str, self.box[:3]), "--size", *map(str, self.box[3:]),
            "--threads", str(threads), "--pose-ranker", os.fspath(ranker),
        ]
        if budget != "full":
            self.command.extend(("--search-budget", budget))
            self.kwargs["budget"] = budget
        if pocket_triplets:
            self.command.append("--pocket-triplets")
            self.kwargs["pocket_triplets"] = True
        self.site_extra = site_extra
        if site_field is not None:
            self.command.extend(("--site-field", os.fspath(site_field), "--site-strength", str(site_strength)))
            if site_extra:
                self.command.append("--site-extra")
            self.kwargs.update(site_field=site_field, site_strength=site_strength, site_extra=site_extra)
        elif site_extra:
            raise ValueError("Additional site search requires a marker")
        self.seed = seed
        self.timeout = timeout
        self.process = None
        self.enabled = os.name == "posix"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            process.stdout.close()

    def _single(self, path):
        binary, receptor, center, size = self.args
        return archive.predict(binary, receptor, path, center, size, **self.kwargs)

    def _request(self, path):
        deadline = time.monotonic() + self.timeout
        if self.process is None:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, bufsize=0,
            )
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
        limits = dict(command=self.command, deadline=deadline, timeout=self.timeout)
        request = struct.pack("<IQ", 8 + len(path), self.seed) + path
        _transfer(self.process.stdin, request, writing=True, **limits)
        header = bytearray(_REPLY.size)
        _transfer(self.process.stdout, header, writing=False, **limits)
        status, length = _REPLY.unpack(header)
        if status not in (0, 1) or length > _MAX_RESPONSE:
            raise ValueError("Unexpected response from archive process")
        response = bytearray(length)
        _transfer(self.process.stdout, response, writing=False, **limits)
        if status:
            # A valid one-off request may exceed the worker's size limits.
            return None
        result = archive.decode(response, expected_box=self.box, expected_seed=self.seed,
                                expected_mode=archive._RANKED, site_extra=self.site_extra)
        if self.site_extra:
            result["site_extra"] = True
        return result

    def __call__(self, path):
        encoded = os.fsencode(path)
        if not self.enabled or not 0 < len(encoded) <= 4096 or b"\0" in encoded:
            return self._single(path)
        try:
            result = self._request(encoded)
        except subprocess.TimeoutExpired:
            self.close()
            raise
        except (EOFError, OSError, ValueError):
            # This includes older exporters which do not recognize --worker.
            self.close()
            self.enabled = False
            result = None
        if result is None:
            return self._single(path)
        return result


def pipeline(executor, search, records):
    """Run the next ligand's native search while Python ranks this ligand.

    Keep a single search worker and at most two outstanding requests. Resolve
    each future inside the caller's per-ligand error handler, in input order.
    """
    if executor is None:
        for path, row in records:
            yield path, row, search
        return
    pending = None
    for path, row in records:
        future = executor.submit(search, path)
        if pending is not None:
            yield pending
        pending = (path, row, lambda _, job=future: job.result())
    if pending is not None:
        yield pending
