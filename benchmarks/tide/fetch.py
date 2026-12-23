"""Fetch only the PDB entries and components in the registered candidate set."""
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path("build/tide/data")
root.mkdir(parents=True, exist_ok=True)
def get(name):
    path = root / name
    if path.exists():
        return
    remote = "download/" if name.endswith(".gz") else "ligands/download/"
    url = "https://files.rcsb.org/" + remote + name
    tmp = path.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "45", url, "-o", tmp], check=True)
    tmp.rename(path)

files = set()
for row in csv.DictReader(Path(__file__).with_name("candidates.csv").open()):
    files.update(row[k] + ".cif.gz" for k in ("receptor", "query"))
    files.update(row[k] + ".cif" for k in ("ligand", "site"))
with ThreadPoolExecutor(4) as pool:
    list(pool.map(get, sorted(files)))
