---
name: fixed-dock
description: Use the Fixed Dock research artifact to prepare molecular inputs, dock at a protein pocket, screen a library, compare receptor states, or reproduce its docking benchmarks. Use for tasks in this repository that involve PDB, mmCIF, SMILES, SDF, CCD ligands, pocket qualification, or interpretation of Fixed Dock results.
---

# Fixed Dock

Work from the project root. Read [installation](../../../docs/installation.md) for the native build and Python environment, then choose the matching [workflow](../../../docs/workflows.md). The [command reference](../../../docs/command-reference.md) lists input formats and outputs. Treat the project as an unsupported research artifact.

- Use `python -m fixed_dock` for automatic receptor and ligand conversion. Use the native CLI for prepared CCD batches, persistent streams, or explicit scoring and search options. Keep input IDs and check per-record statuses in `scores.tsv`.
- With a known pocket, use the supplied center, residue IDs, or a deposited ligand instance. With only a receptor, use the P2Rank workflow if the dependency is available. Site coordinates must match the actual receptor coordinate frame.
- With known binders, use similarity for a ligand-only shortlist. Fit a label model when there are measured positives and negatives. With neither, use the diversity sampler or dock directly at a defined site.
- With several receptor structures, keep their sites and ranks separate unless a held-out campaign has qualified a calibrated ensemble. Keep pose RMSD and assay screening endpoints separate in reports.
- For a new campaign, select a scaffold or time split before fitting. Read the qualification report before screening. Use the [benchmark evidence](../../../benchmarks/results/README.md) to cite specific cohorts and their limitations.
