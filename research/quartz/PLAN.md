# Quartz · choosing among plausible docking poses

A CPU study on the five purged Headwaters 1.0 training folds. We wrote these criteria after reproducing Jade's two searches and reviewing its earlier results, before fitting the new scores. No validation, test or external runs are part of this round.

## What would justify a new engine?

The primary measure is the mean, over the 92 cross-docking protein groups, of each group's fraction of valid first poses within 2 Å. Require the same pose to meet the symmetry-aware heavy-atom RMSD cutoff and all 20 physical checks. Keep all failures in the denominator. Report case counts, ≤1 Å counts, group wins and losses, changes in each check fold, redocking and paired intervals resampling whole groups. All development estimates are subject to selection.

Jade achieved 56.76% over groups, 1,846 of 3,521 cases and 760 hits at 1 Å. It averaged 66.14% across the 145 redocking groups. We will seek all of the following for an accuracy breakthrough.

- At least **63%** over cross-docking groups and **1,972 of 3,521** cases (56.0%).
- A positive paired group difference against Jade in at least four folds and a lower 95% bootstrap bound above zero overall.
- At least 760 cross-docks within 1 Å and no more than two percentage points lost on the redocking group mean.

Use one CPU thread, fewer than 1,000 fitted coefficients across the prediction path, no tree or neural model, and only the receptor, query conformer and numerical box at inference. Include settings and coefficient counts in the report. Never use the group, task, ligand identity, another case, an experimental pose or a template as a predictive feature. Start with the two Jade search pools. Refit the weights separately in each fold, excluding purged examples even from normalization and model-derived features.

## Three operating points to investigate

| Priority | Training group target | Mean seconds per single ligand |
|---|---:|---:|
| Accuracy | 63% | 5–10, flexible |
| Routine use | 58% | 2 |
| Throughput | 52% | 0.75 |

These are design targets. Optimize accuracy first. Only keep settings that improve accuracy or runtime over the other settings at comparable cost. Compare end-to-end CPU timings on the same hardware and inputs, separately from measurements on cached poses. Use the held-out fold fit for each command. Report average and tail time. A configuration with an intermediate score and worse runtime than another has no place on the frontier.

## Experiment order

1. Count the known good poses left at ranks 1, 3, 9, 24, 48 and in the full search, before refinement. The diagnostic may see training labels. This gives lower and upper bounds for each shortlist. Also count the number of distinct orientations a scorer could reasonably compare.
2. Change how the score distinguishes competing orientations. Compare directly fitted probabilities over whole binding modes with Jade's regression on individual poses. Penalize repeated samples of the same alternative and test the contribution of agreement between the two searches. Keep the candidates, motion model and safety checks fixed in the comparison.
3. Test a different source of evidence. Move more than one plausible pose, then evaluate which interactions persist under displacement and which poses converge. Evaluate separate movement and selection effects. Fits that use the output of another model must use only that fold's training side to build both models.
4. Use the strongest comparisons to choose where to spend time. Test single-search and two-search variants. Consider extra computation on ambiguous cases if the affected cases support it.

Choose promising designs using training-only distance screens. Require the full physical checks on the measured finalists. Keep a record of failed designs. A future validation submission requires a separate freeze and decision. Jade has already used the original Headwaters release test. Another use could support a comparison but would not give us a second unseen test.
