"""Check signed ensemble inputs, receptor pairing, and partial tool failures."""

import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.ligand_preparation import write_ccd
from benchmarks.run import ATOM_FIELDS, place
from fixed_dock import ensemble, interactions
from fixed_dock.ensemble_contacts import CCD_NAMES
from fixed_dock.templates import digest


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def fixture(root):
    graph = write_ccd(place(Chem.MolFromSmiles("CO"), [(0., 0., 0.), (1.4, 0., 0.)]), root, 1)
    paths, mappings, tables = [], [], []
    for number, (x, y) in enumerate(((0, 0), (40, 3)), 1):
        run = root / f"run-{number}"
        prepared = run / "prepared"
        prepared.mkdir(parents=True)
        (prepared / "library.cif").write_bytes(graph.read_bytes())
        receptor = prepared / "receptor.cif"
        rec_cif = gemmi.cif.Document()
        rec = rec_cif.add_new_block("protein")
        rec.init_loop("_entity_poly.", ("entity_id", "type")).add_row(["1", "polypeptide(L)"])
        atoms = rec.init_loop("_atom_site.", ATOM_FIELDS)
        for label, author in (("AA", "Q"), ("BB", "Y")):
            atoms.add_row(f"ATOM C CA ALA {label} 1 8 . {x} {y} 0 1 1 {author} 81 B".split())
        rec_cif.write_file(str(receptor))
        pose_cif = gemmi.cif.Document()
        pose = pose_cif.add_new_block("ligand")
        atoms = pose.init_loop("_atom_site.", ATOM_FIELDS)
        for model, dx in enumerate((.5, 9.5), 1):
            for name, symbol, length in (("C1", "C", 0.), ("O2", "O", 1.4)):
                atoms.add_row(f"HETATM {symbol} {name} candidate_1 L 1 1 . {x+dx+length} {y} 0 1 {model} L 1 ?".split())
        pose_cif.write_file(str(run / "pose.cif"))
        paths.append(run)
        mappings.append(dict(source=number, run=run.name, label_chain="AA", receptor_sha256=digest(receptor),
                             to_first={"rotation": np.eye(3).tolist(), "shift": [-x, 0, 0]}))
        tables.append([dict(index="1", id="original\tidentifier\nline two", status="docked",
                            heavy_atoms="2", poses="2", pose_file="pose.cif")])
    with patch.object(ensemble, "load_runs", return_value=(mappings, tables)):
        ensemble.combine(paths, root / "ensemble", modes=4, method="roundrobin")
    return root / "ensemble"


class EnsembleContactsTest(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ensemble = fixture(self.root)
        self.manifest = self.ensemble / "ensemble.json"
        self.info = json.loads(self.manifest.read_text())

    def args(self, **kwargs):
        defaults = dict(ensemble=self.ensemble, index=[1], modes=None, cutoff=1., ph=7., plip=False,
                        prolif=False, pdb2pqr="pdb2pqr", out_dir=self.root / "profile")
        return SimpleNamespace(**(defaults | kwargs))

    def update_manifest(self, **kwargs):
        self.manifest.write_text(json.dumps(self.info | kwargs), encoding="utf-8")

    def test_coordinates_names_and_source_denominators(self):
        args = self.args()
        report = interactions.analyze(args)
        self.assertEqual(report["coordinate_frame"], "source_receptor")
        self.assertEqual(report["analyzed_poses"], {"distance": 4})
        self.assertEqual(self.info["ligands"][0]["ccd_atom_names"], ["C1", "O2"])
        for extension in ("sdf", "tsv"):
            self.assertEqual(self.info[f"ensemble_{extension}_sha256"], digest(self.ensemble / f"ensemble.{extension}"))
        self.assertEqual({(row["source"], row["source_model"]) for row in report["poses"]},
                         {(1, 1), (1, 2), (2, 1), (2, 2)})
        contacts = read_tsv(args.out_dir / "interactions.tsv")
        self.assertEqual([(r["source"], r["source_model"], r["rank"], r["ligand_atom"]) for r in contacts],
                         [("1", "1", "1", "C1"), ("2", "1", "2", "C1")])
        self.assertEqual({(r["label_chain"], r["auth_chain"], r["auth_seq"]) for r in contacts}, {("AA", "Q", "81")})
        self.assertEqual({r["id"] for r in contacts}, {"original\tidentifier\nline two"})
        frequencies = read_tsv(args.out_dir / "frequencies.tsv")
        self.assertEqual([(r["source"], r["poses_with_contact"], r["poses_analyzed"], r["fraction"]) for r in frequencies],
                         [("1", "1", "2", "0.500000"), ("2", "1", "2", "0.500000")])

    def test_cli_rank_limit_and_typed_failures(self):
        output = self.root / "partial"
        directories = []

        def plip(atoms, work):
            directories.append(work)
            res, site = atoms[0]
            if float(site[8]) > 10:
                def identify(_):
                    raise LookupError("synthetic missing ligand")
                return identify
            return lambda mol: [("polar", res, "", "", "")] * 2

        def prolif(atoms, work, *_):
            directories.append(work)
            res, site = atoms[0]
            if float(site[8]) < 10:
                raise ImportError("synthetic setup failure")
            return lambda mol: [("polar", res, "", "", "")]

        argv = ["interactions", "--ensemble", str(self.ensemble), "--index", "1", "--modes", "2",
                "--out-dir", str(output), "--plip", "--prolif", "--cutoff", "1"]
        with patch("sys.argv", argv), patch.object(interactions, "plip_tool", side_effect=plip), \
                patch.object(interactions, "prolif_tool", side_effect=prolif), patch("sys.stdout", StringIO()):
            self.assertEqual(interactions.main(), 1)
        self.assertEqual(len(set(directories)), 4)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual([(r["source"], r["rank"]) for r in summary["poses"]], [(1, 1), (2, 2)])
        self.assertEqual(summary["analyzed_poses"], {"distance": 2, "plip": 1, "prolif": 1})
        self.assertEqual(summary["failed_poses"], {"prolif": 1, "plip": 1})
        self.assertEqual([(row["method"], row["stage"], row["source"], row["error_type"]) for row in summary["errors"]],
                         [("prolif", "setup", 1, "ImportError"), ("plip", "pose", 2, "LookupError")])
        typed = [r for r in read_tsv(output / "frequencies.tsv") if r["method"] != "distance"]
        self.assertEqual([(r["source"], r["method"], r["poses_with_contact"], r["poses_analyzed"]) for r in typed],
                         [("1", "plip", "1", "1"), ("2", "prolif", "1", "1")])

    def test_file_hashes_and_unsafe_paths(self):
        args = self.args()
        for name in ("ensemble.tsv", "ensemble.sdf", "receptors/receptor-2.cif"):
            path = self.ensemble / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                interactions.analyze(args)
            self.assertFalse(args.out_dir.exists())
            path.write_bytes(original)

        sources = [{**source} for source in self.info["sources"]]
        sources[1]["receptor"] = "../outside.cif"
        self.update_manifest(sources=sources)
        with self.assertRaisesRegex(ValueError, "Invalid ensemble receptor path"):
            interactions.analyze(args)
        self.update_manifest(schema=None)
        with self.assertRaisesRegex(ValueError, "Regenerate"):
            interactions.analyze(args)
        self.update_manifest()
        receptor = self.ensemble / "receptors/receptor-2.cif"
        outside = self.root / "outside.cif"
        receptor.rename(outside)
        receptor.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "inside the ensemble"):
            interactions.analyze(args)

    def test_semantically_invalid_unselected_pose_is_rejected(self):
        sdf = self.ensemble / "ensemble.sdf"
        original = sdf.read_bytes()
        for prop, value, message in (("fixed_dock_label_chain", "BB", "does not match the TSV"),
                                     (CCD_NAMES, '["O2", "C1"]', "atom identities"),
                                     ("fixed_dock_rank", "2", "does not match the TSV")):
            with self.subTest(property=prop):
                sdf.write_bytes(original)
                poses = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
                poses[-1].SetProp(prop, value)
                with Chem.SDWriter(str(sdf)) as writer:
                    for mol in poses:
                        writer.write(mol)
                self.update_manifest(ensemble_sdf_sha256=digest(sdf))
                args = self.args(modes=1)
                with self.assertRaisesRegex(ValueError, message):
                    interactions.analyze(args)
                self.assertFalse(args.out_dir.exists())
