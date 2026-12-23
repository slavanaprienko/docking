# CPU accuracy research

Local research configuration following Docking 0.13.0. This directory preserves the experimental training, inference and evaluation commands. The released benchmark tables refer to the v0.13.0 methods.

## Candidate selection

[Astex shortlist diagnostic](ASTEX_ORACLE.md) and [coverage across the four CPU benchmarks](RANKING_CEILINGS.md) establish the attainable ceiling for ranking the existing nine-pose lists.

Meridian learns a nonlinear ranking from the native 890-dimensional interaction basis and energy. Its training archive excludes the PDB endpoints of the benchmark panels. Sextant constructs pairs of distinct ligands from the same non-benchmark protein accession, aligns their local protein structures and learns how much template overlap and chemical interaction scores should influence the pose ranking. Quay extends this approach by generating new cross-docking candidate pools against the alternative experimental receptor and training on the resulting candidate scores and interaction features.

## Candidate generation

Site-guided search builds an element-sensitive spatial attraction field around the separately bound template molecule. The `--site-extra` configuration preserves the ordinary search and adds a half-budget guided search. The independent shape-alignment experiment adds RDKit conformers aligned to the template and optimizes them with the native engine. Arclight generates additional low-strain geometry for flexible ligands and rings from the query chemistry alone.

## Experiment environment

Run from the checkout root. The training scripts use the extracted inputs, answers, and prior outputs under `build/frontier`, and the independent training corpus under `../sol_corpus/full`. The full score scripts require the pinned PoseBusters 0.4.4/RDKit 2024.09.1 evaluator. Python ranking experiments require LightGBM 4.6.0 in the development environment. The shape generator uses RDKit 2024.09.1. The candidate generation and model training environment uses the repository's standard RDKit version.

The experimental models and benchmark runs are local artifacts.
