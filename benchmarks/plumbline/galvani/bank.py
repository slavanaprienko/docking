"""Verify and open a receptor-only Galvani preparation."""

from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path

from .prepare import SCHEMA, VARIANTS, digest, parse_atoms


@dataclass(frozen=True)
class Protein:
    key: str
    atoms: list
    state: dict
    errors: dict


class Bank:
    def __init__(self, root):
        self.root = Path(root)
        self.seal = digest((self.root / "seal.sha").read_bytes())
        paths = ("recipe.json", "index.jsonl", "report.jsonl")
        expected = "".join(
            digest((self.root / n).read_bytes()) + "  " + n + "\n" for n in paths
        )
        if (self.root / "seal.sha").read_text() != expected:
            raise ValueError("Corrupt preparation manifest")
        self.recipe = json.loads((self.root / "recipe.json").read_bytes())
        if self.recipe["schema"] != SCHEMA or self.recipe["variants"] != {
            k: list(v) for k, v in VARIANTS.items()
        }:
            raise ValueError("Unexpected preparation scheme")
        self.index = {}
        for line in (self.root / "index.jsonl").read_bytes().splitlines():
            raw, prepared, *_ = json.loads(line)
            if raw in self.index:
                raise ValueError("Repeated source")
            self.index[raw] = prepared
        rows = [
            json.loads(line)
            for line in (self.root / "report.jsonl").read_bytes().splitlines()
        ]
        self.report = {r["protein"]: r for r in rows}
        if len(self.report) != len(rows) or set(self.index.values()) != set(
            self.report
        ):
            raise ValueError("Incomplete receptor preparation")

    @lru_cache(maxsize=4)
    def by_digest(self, raw):
        key = self.index[raw]
        meta = self.report[key]
        stream = gzip.decompress((self.root / "streams" / (raw + ".gz")).read_bytes())
        states = (self.root / "states" / (key + ".json.gz")).read_bytes()
        if digest(stream) != key or digest(states) != meta["content"]:
            raise ValueError("Prepared protein failed checksum")
        obj = json.loads(gzip.decompress(states))
        atoms = parse_atoms(stream.decode())
        if (
            obj["protein"] != key
            or obj["schema"] != SCHEMA
            or len(atoms) != obj["atoms"]
        ):
            raise ValueError("Mismatched protein identity")
        for step in ("pka", *VARIANTS):
            if (step in obj) == (step in meta["error"]):
                raise ValueError("Ambiguous preparation status")
        return Protein(key, atoms, obj, meta["error"])

    def load(self, source):
        """Only raw receptor bytes identify the cache entry."""
        return self.by_digest(digest(Path(source).read_bytes()))
