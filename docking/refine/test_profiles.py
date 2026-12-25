"""Check budget routing, site controls and the lightweight tree evaluator."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from docking import __version__
from docking.cli import main
from . import accurate, quay
from .profiles import PROFILES

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "benchmarks/weights/refinement"


class ProfileTests(unittest.TestCase):
    def parse(self, *args):
        with patch("docking.refine.__main__.run", return_value=0) as run:
            self.assertEqual(main(["cpu", "--receptor", "protein.cif", "--smiles", "CCO",
                                   "--out-dir", "output", *args]), 0)
        return run.call_args.args[0]

    def test_cli_summary_matches_inference(self):
        from benchmarks.trim.config import DEFAULTS
        from benchmarks.pareto.run import recipe
        self.assertEqual([recipe(code) for code in DEFAULTS],
                         [(k, profile.budget, False) for k, profile in PROFILES.items()])

    def test_default_and_overrides(self):
        for name, config in PROFILES.items():
            args = self.parse("--profile", name, "--cocrystal-instance", "C")
            self.assertEqual((args.search_budget, args.ensemble, args.weft_min_rotors),
                             (config.budget, config.ensemble, config.weft_min_rotors))
            self.assertTrue(args.rosette)
            self.assertEqual(args.condition, config.weft_min_rotors is not None)
            self.assertEqual(args.seed, 17)
            box = self.parse("--profile", name, "--center", "1", "2", "3", "--search-budget", "half")
            self.assertEqual(box.search_budget, "half")
            self.assertFalse(box.rosette or box.condition)
            self.assertEqual(box.wide_rank, not config.archive_only)
        default = self.parse("--cocrystal-instance", "C")
        self.assertEqual((default.profile, default.search_budget, default.weft_min_rotors),
                         ("deep", "full", 4))
        self.assertTrue(default.ensemble)

    def test_box_only(self):
        with patch("docking.site.site_box", return_value=([1., 2., 3.], [20., 21., 22.])):
            args = self.parse("--profile", "deep", "--site", "site.sdf", "--box-only")
        self.assertFalse(args.rosette or args.condition)
        self.assertTrue(args.wide_rank)
        self.assertEqual(args.size, [20., 21., 22.])

    @unittest.skipUnless((ROOT / "build/docking-pose-archive").is_file()
                         and any((ROOT / "build").glob("libdocking-rigid.*")),
                         "Build the CPU refinement targets first")
    def test_first_pose_and_site_bounds(self):
        with TemporaryDirectory() as temp:
            def invoke(profile, modes, *extra):
                out = Path(temp) / f"{profile}-{modes}-{len(extra)}"
                args = ["cpu", "--receptor", str(ROOT / "benchmarks/structures/3PTB.cif"),
                        "--chain", "A", "--cocrystal-instance", "C", "--smiles", "NC(=N)c1ccccc1",
                        "--profile", profile, "--threads", "1", "--modes", str(modes),
                        "--out-dir", str(out), *extra]
                with redirect_stdout(StringIO()):
                    self.assertEqual(main(args), 0)
                run = json.loads((out / "run.json").read_text())
                self.assertEqual(run["profile"], profile)
                self.assertEqual(run["docked"], 1)
                self.assertEqual(run["versions"]["docking"], __version__)
                self.assertTrue(all(run["versions"][k] for k in
                                    ("python", "scipy", "rdkit", "gemmi", "numpy", "threadpoolctl")))
                self.assertEqual(run["box_only"], "--box-only" in extra)
                self.assertEqual(run["native_timeout_s"], 180.)
                self.assertFalse(run["regenerate_3d"])
                self.assertEqual(run["search_budget"], PROFILES[profile].budget)
                self.assertEqual(run["ensemble"], PROFILES[profile].ensemble)
                if run["ensemble"]:
                    self.assertEqual(run["ensemble_runtime"], "tiller")
                self.assertFalse({"torch", "lightgbm"} & run["versions"].keys())
                poses = (out / "poses/ligand-1-poses.sdf").read_text().split("$$$$")
                self.assertLessEqual(len(poses)-1, modes)
                self.assertIn("M  END", poses[0])
                return run, poses[0]

            for profile in PROFILES:
                with self.subTest(profile=profile):
                    one, first = invoke(profile, 1)
                    many, top = invoke(profile, 9)
                    box, chosen = invoke(profile, 1, "--box-only")
                    box_many, top_box = invoke(profile, 9, "--box-only")
                    self.assertEqual(chosen, top_box)
                    self.assertEqual(box["models"], box_many["models"])
                    self.assertFalse({"sounder", "gannet", "helm"} & one["models"].keys())
                    if profile == "sprint":
                        self.assertNotIn("box_selector", box)
                    else:
                        self.assertEqual(box["box_selector"], "passage")
                        self.assertTrue({"sounder", "gannet"} <= box["models"].keys())
                        self.assertEqual(box["ensemble"], bool(box["box_coefficients"][0]))
                    self.assertEqual(first, top)
                    self.assertTrue(one["rosette"] and many["rosette"])
                    self.assertFalse(box["rosette"] or box["site_extra"] or box["quay"])
                    self.assertEqual(box["wide_rank"], not PROFILES[profile].archive_only)
                    self.assertEqual(box["center"], one["center"])
                    self.assertEqual(box["size"], one["size"])

    @unittest.skipUnless((ROOT / "build/docking-pose-archive").is_file()
                         and any((ROOT / "build").glob("libdocking-rigid.*")),
                         "Build the CPU refinement targets first")
    def test_pipelined_library_keeps_duplicate_names_and_failed_records(self):
        with TemporaryDirectory(prefix="library with spaces ") as temp:
            inputs = Path(temp) / "query list.smi"
            inputs.write_text("NC(=N)c1ccccc1 same\nC.C fragment\nCCO same\n")
            for profile in PROFILES:
                with self.subTest(profile=profile):
                    out = Path(temp) / profile
                    args = ["cpu", "--receptor", str(ROOT / "benchmarks/structures/3PTB.cif"),
                            "--chain", "A", "--cocrystal-instance", "C", "--ligand", str(inputs),
                            "--profile", profile, "--threads", "2", "--pipeline", "--modes", "1",
                            "--timeout", "90", "--out-dir", str(out)]
                    with redirect_stdout(StringIO()):
                        self.assertEqual(main(args), 1)
                    run = json.loads((out / "run.json").read_text())
                    self.assertEqual((run["requested"], run["docked"], run["pipeline_workers"]), (3, 2, 1))
                    self.assertEqual(run["native_timeout_s"], 90.)
                    with (out / "scores.tsv").open(newline="") as f:
                        rows = list(csv.DictReader(f, delimiter="\t"))
                    self.assertEqual([r["id"] for r in rows], ["same", "fragment", "same"])
                    self.assertEqual([r["status"] for r in rows], ["docked", "preparation_failed", "docked"])
                    self.assertFalse(rows[1]["pose_file"])
                    files = {out / r["pose_file"] for r in rows if r["pose_file"]}
                    self.assertEqual(len(files), 2)
                    saved = {f: f.read_bytes() for f in files}
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                        main(args)
                    self.assertEqual(exc.exception.code, 2)
                    self.assertEqual(saved, {f: f.read_bytes() for f in files})

    def test_conflicts(self):
        for flag in (("--method", "choice"), ("--inlay",), ("--profile", "unknown")):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.parse("--profile", "scout", "--cocrystal-instance", "C", *flag)

    def test_empty_search_reports_how_to_retry_without_changing_the_budget(self):
        from .prediction import validate
        pool = dict(poses_A=np.empty((0, 2, 3)), native_energy=np.empty(0), evidence=np.empty(0),
                    preference=np.empty(0), ccd_names=np.array(["C1", "C2"]),
                    baseline_indices=np.empty(0, dtype=int), ranked_indices=np.empty(0, dtype=int))
        with self.assertRaisesRegex(ValueError, "no poses.*--seed.*--search-budget"):
            validate(pool)
        for replacement in (dict(ccd_names=np.array("C1")), dict(evidence=np.ones(1)),
                            dict(poses_A=np.empty((1, 2, 3)))):
            with self.assertRaisesRegex(ValueError, "Invalid ranked archive"):
                validate(dict(pool, **replacement))

    def test_compact_tree_shapes(self):
        model = quay.load(WEIGHTS / accurate.QUAY, compact=True)
        self.assertEqual(model.feature.shape, (120, 30))
        self.assertEqual(model.predict(np.zeros((0, 126))).shape, (0,))
        for data in (np.empty((2, 127)), np.full((2, 126), np.nan)):
            with self.assertRaisesRegex(ValueError, "126 finite"):
                model.predict(data)

    @unittest.skipUnless(find_spec("lightgbm"), "reference tree runtime unavailable")
    def test_tree_thresholds(self):
        path = WEIGHTS / accurate.QUAY
        compact = quay.load(path, compact=True)
        reference = quay.load(path)
        rng = np.random.default_rng(3)
        columns = compact.feature.ravel()
        for dtype in (np.float32, np.float64):
            features = rng.normal(size=(len(columns), 126)).astype(dtype)
            exact = compact.threshold.ravel().astype(dtype)
            for limits in (exact, np.nextafter(exact, dtype(np.inf)), np.nextafter(exact, dtype(-np.inf))):
                features[np.arange(len(columns)), columns] = limits
                np.testing.assert_array_equal(compact.predict(features), reference.predict(features, num_threads=1))
            near_zero = np.array([-.5, -1., 0., .5, 1.]) * np.float32(1e-35)
            features = rng.choice(np.r_[near_zero, -1., 1.], size=(1000, 126)).astype(dtype)
            np.testing.assert_array_equal(compact.predict(features), reference.predict(features, num_threads=1))
