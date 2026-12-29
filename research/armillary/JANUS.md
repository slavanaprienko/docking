# Janus · learn the cost of reversing a pose

A ligand can fill the correct volume while placing its functional groups at the wrong ends. Which contacts distinguish those alternatives? Our current scoring models get most of their supervision from poses already produced by a search. That ties the fit to poses one search happens to retain. We will try a second source of examples.

## Training contrast

Start with the measured position in an allowed training complex. Use a proper rotation of the same ligand to exchange its ends while preserving its internal geometry. Optimize the overlap through repeated one-to-one assignments of *positions*. Element types, fitted scores, the receptor and the experimental distance are all unavailable to this matching procedure. Use different initial rotations to find other close overlaps. Keep the coordinates of every atom in molecular order. A match between positions must never swap the atom identities in the ligand.

Measure the cost of these rotations in the receptor. Treat small displacements of each orientation in the same way and apply the same clearance correction to every member. Two positions related by a chemical symmetry must never provide a false contrast. Compute symmetry-aware training distances, and separate a close shape match from a correct chemical orientation. Keep a control with only ordinary rotations. Keep a control trained on placements from the unfitted searches.

The energy can use only terms measurable on a single placement, without a trajectory, source-specific score or knowledge of which orientation was the starting one. Train an empirical score on these contrasts with and without the plane measurements. For each outer fold fit only on its permitted training side. For each fitting example that supplies a score to a selector, apply the second exclusion as well.

## Inference and decision

The proposed specialist ranks positions that the six searches already supplied. Its only inputs are a pose, the receptor and the box. It has no experimental position to start from. We can compare the score by itself and in a small linear selector with the initial Truss observations. Assess both first-pose accuracy and selection among very similar poses. If the score distinguishes useful reversals, also test proposing new shapes from the predicted coordinates alone.

Use the same [eligibility criteria](PLAN.md) and record all comparisons. Never count a synthetic training pair or a geometry-only diagnostic as a recovered case.
