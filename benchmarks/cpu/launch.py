"""Run the six CPU controls against a prepared benchmark directory."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from meeko import MoleculePreparation,PDBQTWriterLegacy
from rdkit import Chem
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("table", help="Roster CSV inside root")
parser.add_argument("methods", nargs="+", choices=("trim", "vina", "qvina2", "gnina", "ensemble", "smina"))
parser.add_argument("--tools", type=Path, required=True, help="Directory containing comparator executables")
parser.add_argument("--release", type=Path, required=True, help="Built Docking source checkout")
parser.add_argument("--obabel", default="obabel")
args = parser.parse_args()
root = args.root.resolve()
table = args.table
methods = args.methods
tools = args.tools.resolve()
release = args.release.resolve()
# Resolve the module in the selected source tag, so the benchmark targets that checkout.
module = next(path.parent.name for path in release.glob("*/cli.py")
              if (path.parent / "refine").is_dir()) + ".refine"
roster=list(csv.DictReader(open(root/table)))
env=os.environ.copy()
env.pop("PYTHONPATH",None)
for i,r in enumerate(roster):
    if i%int(os.environ.get("LANES",1))!=int(os.environ.get('LANE',0)):continue
    key=r['target']
    if r['status']!='included':continue
    source=root/'inputs'/key
    pdbqt=root/'pdbqt'/key
    if ('vina' in methods or 'qvina2' in methods) and not (pdbqt/'query.pdbqt').exists():
        pdbqt.mkdir(parents=True,exist_ok=True)
        try:
            subprocess.run([args.obabel,source/'protein.pdb','-O',pdbqt/'protein.pdbqt','-xr','-p','7.4'],check=True,timeout=60)
            q=Chem.AddHs(Chem.MolFromMolFile(str(source/'query.sdf')),addCoords=True)
            setup,=MoleculePreparation().prepare(q)
            text,ok,msg=PDBQTWriterLegacy.write_string(setup,add_index_map=True)
            if not ok:raise ValueError(msg)
            (pdbqt/'query.pdbqt').write_text(text)
        except Exception as e:print(key,repr(e))
    center, size = json.loads((source / "box.json").read_text())
    box = [item for name, values in (("center", center), ("size", size))
           for axis, v in zip("xyz", values) for item in ("--" + name + "_" + axis, str(v))]
    index = i % len(methods)
    for engine in methods[index:] + methods[:index]:
        d = root / "runs" / key / engine
        d.mkdir(exist_ok=True, parents=True)
        if (d / "result.json").exists():
            continue
        if engine == "trim":
            location = (["--rosette", "--site", source / "site.sdf"] if (source / "site.sdf").exists()
                        else ["--center", *map(str, center), "--size", *map(str, size)])
            cmd = [sys.executable, "-m", module, "--threads", "1", *location, "--receptor", source / "protein.pdb", "--ligand",
                   source / "query.sdf", "--out-dir", d / "out", "--seed", "17", "--modes", "9"]
        else:
            cmd = [tools / ("gnina" if engine=="ensemble" else engine), "--cpu", "1", "--seed", "17", "--num_modes", "9",
                   "--exhaustiveness", "8", *box]
            if engine in ("gnina","ensemble","smina"):
                if engine == "gnina": cmd += ["--cnn", "fast"]
                if engine != "smina": cmd += ["--cnn_scoring","rescore","--no_gpu"]
                cmd += [
                        "-r", source / "protein.pdb", "-l", source / "query.sdf", "-o", d / "out.sdf"]
            else:
                cmd += ["--receptor", pdbqt / "protein.pdbqt", "--ligand", pdbqt / "query.pdbqt",
                        "--out", d / "out.pdbqt"]
        with (d / "log").open("w") as log:
            start = time.monotonic()
            try:
                status = subprocess.run(cmd, cwd=release, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=300).returncode
            except subprocess.TimeoutExpired:
                status = 124
            elapsed = time.monotonic() - start
        r = dict(target=key, engine=engine, seconds=elapsed, status=status)
        (d / "result.json").write_text(json.dumps(r))
        print(r, flush=True)
