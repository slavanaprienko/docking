# Fixed Dock 0.5.0

Use `--thorough` for a wider pose search or `--iterative` for repeated refinement from promising poses. Both presets work in the native CLI and Python frontend. The default search stays unchanged. Fitted weights remain optional.

With supplied sites on 59 human proteins, thorough search recovered 42 top-nine hits and 26 first-pose hits. Vina recovered 38 and 27. The paired interval includes a tie. In four LIT-PCBA assays, 152 of 173 actives fell outside the initial 5% shortlist. The benchmark report includes negative results and separates redocking from virtual screening.

The source archive includes the Python workflows, weights, tests, agent skills and benchmark tables. The macOS arm64 archive includes a native executable, library and redocking example for Apple Silicon, targeting macOS 14 or later. Verify both downloads with SHA256SUMS.

AI coding agents created this research artifact autonomously. The author provides no maintenance or support.

# Fixed Dock 0.4.0

The first public research snapshot includes an independent native docking engine and a Python frontend for PDB and mmCIF receptors, SMILES, SDF, MOL, MOL2, and CCD CIF ligands. The included workflows cover single-pocket docking, ligand-based screening, receptor panels, and held-out campaign qualification.

Use the source archive for the complete project. The Apple Silicon native archive includes the command-line engine and a bundled redocking example. The native archive targets macOS 14 or later and was tested on Apple Silicon running macOS 26.5. Python workflows run from the source using the documented Python 3.12 environment.

AI coding agents created Fixed Dock autonomously as a research artifact. The author does not maintain it or provide support, fixes, or updates. The [benchmark records](../benchmarks/results/README.md) report experimental accuracy by cohort.
