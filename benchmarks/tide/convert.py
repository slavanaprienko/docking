"""Prepare a shared Vina/QuickVina PDBQT pair before the timing loop."""
import subprocess
from pathlib import Path
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem

base = Path("build/tide")
for folder in sorted((base / "inputs").iterdir()):
    out = base / "pdbqt" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["obabel", str(folder / "protein.pdb"), "-O", str(out / "protein.pdbqt"),
                        "-xr", "-p", "7.4"], check=True, timeout=60)
        mol = Chem.AddHs(Chem.MolFromMolFile(str(folder / "query.sdf")), addCoords=True)
        setup, = MoleculePreparation().prepare(mol)
        text, ok, msg = PDBQTWriterLegacy.write_string(setup, add_index_map=True)
        if not ok:
            raise ValueError(msg)
        (out / "query.pdbqt").write_text(text)
    except Exception as exc:
        print(folder.name, repr(exc))
