"""Score additional PoseX-CD runs with the isolated, pinned PoseX alignment evaluator."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Prepared extension input directory")
    parser.add_argument("--runs", type=Path, help="Separate result directory containing runs/ and pdbqt/ (defaults to root)")
    parser.add_argument("--candidates", type=Path, required=True, help="Frozen expansion candidate metadata")
    parser.add_argument("--evaluator", type=Path, required=True, help="Existing reference07 evaluator directory")
    parser.add_argument("--archive", type=Path, required=True, help="Pinned posex_set.zip, verifier only")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    args = parser.parse_args(argv)
    if not 0 <= args.lane < args.lanes:
        parser.error("Lane must be between zero and lanes-1")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "66e2314ddcd9eea769a8fb000ffe21be5d6bbf799eb3ebe288ad657490eae186":
            parser.error("Unexpected PoseX processed archive checksum")
    sys.path.insert(0, str(args.evaluator.resolve()))
    import align07 as a
    from benchmarks.cpu.extension.evaluate import first_pose

    plan = json.loads((a.RUN / "plan.json").read_text())
    candidates = {row["key"]: row for row in json.loads(args.candidates.read_text())}
    with (args.root / "roster.csv").open() as stream:
        keys = [row["target"] for row in csv.DictReader(stream)]
    if len(set(keys)) != len(keys) or not set(keys) <= candidates.keys():
        raise ValueError("Prepared roster does not match the frozen candidates")
    runs = args.runs or args.root
    with a.pymol2.PyMOL() as app, ZipFile(args.archive) as archive:
        versions = dict(rdkit=a.rdBase.rdkitVersion, numpy=a.np.__version__, pandas=a.pd.__version__,
                        posebusters=a.version("posebusters"), pymol=app.cmd.get_version()[0])
        buster = a.PoseBusters(config="redock", top_n=None, max_workers=0)
        buster.config["loading"]["mol_true"]["load_all"] = True
        if versions != plan["versions"] or a.checksum(a.encode(buster.config)) != plan["redock_config_sha256"] or len(a.FLAGS) != 20:
            raise ValueError("Unexpected evaluator configuration")
        for index, key in enumerate(keys):
            if index % args.lanes != args.lane:
                continue
            members = candidates[key]["members"]
            source = args.root / "inputs" / key
            for result in sorted((runs / "runs" / key).glob("*/result.json")):
                directory = result.parent
                target = directory / "score.json"
                if target.exists():
                    continue
                inference = json.loads(result.read_text())
                if inference["status"] != 0:
                    out = dict(rmsd=None, geometry=False, joint=False,
                               error="preparation" if inference.get("stage") == "preparation" else "engine")
                else:
                    try:
                        mol = first_pose(source, directory, pdbqt=runs / "pdbqt" / key, posex=True)
                        with tempfile.TemporaryDirectory() as temp:
                            tmp = Path(temp)
                            files = a.load_ref(archive, dict(members=dict(reference_protein=members["reference_protein"],
                                                                         ligands=members["references"],
                                                                         protein=members["protein"])), tmp)
                            if files["protein"].read_bytes() != (source / "protein.pdb").read_bytes():
                                raise ValueError("Prepared receptor differs from pinned PoseX receptor")
                            files["predicted"] = tmp / "predicted.sdf"
                            a.Chem.MolToMolFile(mol, str(files["predicted"]))
                            a.align(app.cmd, files, tmp)
                            checked = a.checks(buster, files, tmp)
                        out = dict(rmsd=checked["rmsd"], geometry=checked["geometry"], joint=checked["joint"],
                                   flags={name: value is True for name, value in checked["pb_flags"].items()})
                    except Exception as exc:
                        out = dict(rmsd=None, geometry=False, joint=False, error=repr(exc))
                temporary = target.with_suffix(".json.partial")
                temporary.write_text(json.dumps(out, allow_nan=False) + "\n")
                temporary.replace(target)
                print(key, directory.name, out.get("error", out["joint"]), flush=True)


if __name__ == "__main__":
    main()
