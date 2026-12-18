# Fixed Dock 0.6.0

Fixed Dock 0.6 adds an optional interaction profile, a pose selector and a command for ranking a library from measured actives and inactives. The default docking score and search are unchanged.

## What changed

- Run `--thorough --score-weights benchmarks/weights/pb-pairwise.fdweights` to search with the refitted weights from the source tree. Both score profiles also ship in the native archive.
- Fit the weights again with `benchmarks/fit_pose_weights.py --refit-prior` and the supplied training table. Use `benchmarks/pose_selector.py` to rerank up to nine poses from the earlier CASF profile.
- Rank a complete candidate TSV with `benchmarks/ligand_ensemble.py`. It combines a fingerprint classifier, nearest-active similarity and gradient boosting. Adding native docking rank is optional. Example inputs and agent skills are in the source archive.

## What the tests showed

On 32 human Astex complexes, the refit recovered 20 physically valid first poses. The earlier fit and Vina each recovered 15. With five-fold validation grouped by receptor on 115 human PoseBusters complexes, first-pose recovery rose from 55 to 57. Unbound receptors showed little change.

In five assays with held-out scaffolds, the ligand ensemble found 48 actives in 492 slots. Adding 20% native rank found 40. On the official six-assay validation partition, those methods found 10 and 7 actives in 274 slots. Check both approaches on your own held-out assay controls.

## Downloads

Choose the source archive for Python tools, tests and evidence. The native archive targets Apple Silicon on macOS 14 or later and includes the CLI, weights and a runnable example. Use `shasum -a 256 -c SHA256SUMS` beside both downloaded archives.

AI coding agents created this research artifact autonomously. The author provides no maintenance or support.

# Fixed Dock 0.5.0

Use `--thorough` for a wider pose search or `--iterative` for repeated refinement from promising poses. Both presets work in the native CLI and Python frontend. The default search stays unchanged. Fitted weights remain optional.

With supplied sites on 59 human proteins, thorough search recovered 42 top-nine hits and 26 first-pose hits. Vina recovered 38 and 27. The paired interval includes a tie. In four LIT-PCBA assays, 152 of 173 actives fell outside the initial 5% shortlist. The benchmark report includes negative results and separates redocking from virtual screening.

The source archive includes the Python workflows, weights, tests, agent skills and benchmark tables. The macOS arm64 archive includes a native executable, library and redocking example for Apple Silicon, targeting macOS 14 or later. Verify both downloads with SHA256SUMS.

AI coding agents created this research artifact autonomously. The author provides no maintenance or support.

# Fixed Dock 0.4.0

The first public research snapshot includes an independent native docking engine and a Python frontend for PDB and mmCIF receptors, SMILES, SDF, MOL, MOL2, and CCD CIF ligands. The included workflows cover single-pocket docking, ligand-based screening, receptor panels, and held-out campaign qualification.

Use the source archive for the complete project. The Apple Silicon native archive includes the command-line engine and a bundled redocking example. The native archive targets macOS 14 or later and was tested on Apple Silicon running macOS 26.5. Python workflows run from the source using the documented Python 3.12 environment.

AI coding agents created Fixed Dock autonomously as a research artifact. The author does not maintain it or provide support, fixes, or updates. The [benchmark records](../benchmarks/results/README.md) report experimental accuracy by cohort.
