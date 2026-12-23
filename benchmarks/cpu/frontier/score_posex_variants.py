"""Score experimental PoseX predictions with the pinned protein-aligned verifier."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import sys
import time

from rdkit import Chem
from posebusters.tools.loading import safe_load_mol, safe_supply_mols
from posebusters.modules.rmsd import check_rmsd
from cached_verification import cached_scores, pose_key

sys.path.insert(0, str(Path("../reference07").resolve()))
import align07 as evaluator


def score(directory, shard=0, shards=1):
    plan = json.loads((evaluator.RUN / "plan.json").read_text())
    versions = dict(rdkit=evaluator.rdBase.rdkitVersion, numpy=evaluator.np.__version__,
                    pandas=evaluator.pd.__version__, posebusters=evaluator.version("posebusters"))
    with evaluator.pymol2.PyMOL() as app, evaluator.ZipFile(evaluator.ARCHIVE) as archive:
        versions["pymol"] = app.cmd.get_version()[0]
        buster = evaluator.PoseBusters(config="redock", top_n=None, max_workers=0)
        buster.config["loading"]["mol_true"]["load_all"] = True
        if versions != plan["versions"] or evaluator.checksum(evaluator.encode(buster.config)) != plan["redock_config_sha256"]:
            raise ValueError("Pinned PoseX evaluator mismatch")
        while True:
            folders = [path.parent for path in (directory / "posex").glob("*/result.json")
                       if not (path.parent / "scores.json").exists()
                       and int(hashlib.sha256(path.parent.name.encode()).hexdigest()[:8], 16) % shards == shard]
            if not folders and (directory / "finished").exists():
                break
            for folder in folders:
                key = folder.name
                source = Path("../trim-frontier-posex/frozen") / key
                results = {}
                cache = cached_scores("posex", key) if directory.name.startswith(("synthesis", "release-replay")) else {}
                with TemporaryDirectory() as tmp:
                    work = Path(tmp)
                    prefix = f"posex_set/posex_cross_docking_set/{key}/{key}_"
                    files = evaluator.load_ref(archive, dict(members=dict(
                        reference_protein=prefix + "ref_protein.pdb", ligands=prefix + "ligands.sdf",
                        protein=prefix + "protein.pdb")), work)
                    files["protein"].write_bytes((source / (key + "_model_protein.pdb")).read_bytes())
                    files["predicted"] = work / "predicted.sdf"
                    reference = safe_load_mol(files["ligands"], **buster.config["loading"]["mol_true"])
                    for prediction in sorted(folder.glob("*.sdf")):
                        try:
                            molecule = Chem.MolFromMolFile(str(prediction))
                            identity = pose_key(molecule)
                            if identity in cache:
                                results[prediction.stem] = cache[identity]
                                continue
                            files["predicted"].write_bytes(prediction.read_bytes())
                            evaluator.align(app.cmd, files, work)
                            aligned = next(safe_supply_mols(work / "predicted_aligned.sdf", **buster.config["loading"]["mol_pred"]))
                            rmsd = evaluator.finite(check_rmsd(aligned, reference)["results"]["rmsd"])
                            result = (evaluator.checks(buster, files, work) if evaluator.success(rmsd)
                                      else dict(rmsd=rmsd, geometry=False, joint=False))
                            cache[identity] = result
                        except Exception as error:
                            result = dict(error=repr(error), geometry=False, joint=False)
                        results[prediction.stem] = result
                partial = folder / "scores.tmp"
                partial.write_text(json.dumps(results))
                partial.replace(folder / "scores.json")
                print(key, {name: value["joint"] for name, value in results.items()}, flush=True)
            if not folders:
                time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Shard index must be less than the number of shards")
    score(args.directory, args.shard, args.shards)
