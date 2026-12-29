# Which chemical groups fit a position in this pocket?

Truss missed 1,387 of the training cross-docks. In 609 of those, one of the first five orientations would have passed both the geometry and the physical checks. The other orientations often put the same volume in the same pocket. A good score has to tell which end of the molecule belongs where.

## Oriel

Mask the ligand completely and ask a model about each position. Given only the receptor around that point, how plausible is it to find an aromatic carbon there? An acceptor? A donor? Learn from the measured positions in allowed training examples. Describe the same locations with and without the direction of protein bonds. The receptor features have no access to the element or bonded neighbors of the masked ligand atom. Only when scoring an orientation may we look up the class of its atom.

Compare two tasks. In the first, predict the chemistry given that some ligand atom belongs at the position. In the second, also distinguish measured placements from points sampled by the unfitted docking search. A sampled point may also be a real contact. This task estimates a density ratio against search output and does not label the unobserved locations chemically impossible. Include close perturbations of the measured positions to allow small coordinate errors.

A conditional log-linear model estimates local preferences. Combining them within a pose assumes a degree of independence that neighboring atoms lack. Test the sum, the weakest contacts and grouped contributions. Use one set of physical observations and one coefficient array per model. Count every fitted constant. Compare with the same selector lacking those observations. The scoring rule cannot use the identity of the receptor, the source structure, or poses from any other query.

Use all 4,469 training cases with the Headwaters purges. Each fit for the outer check fold excludes that fold. To supply a prediction on the fitting side of that same fold, also exclude the example’s own fold with its chemical purge. Only the 15 allowed fits can supply features to the selector. Never pass experimental coordinates through the prediction routine or mix the measured training positions with the list being ranked.

Use the original six searches and the original Truss motion field. Keep positions fixed while assessing which pose to rank first. Compare five and nine orientations and examine how often reversing a decision helps. Do not add a second sampler unless the orientation comparison gives a reason. Apply the same [goals and evidence rules](PLAN.md) as for all previous comparisons.
