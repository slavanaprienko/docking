# Libration · learn the direction of a small correction

The Truss first pose is between 2 Å and 2.5 Å in 257 of 3,521 training cross-docks. Another 223 lie between 1.75 and 2 Å and stand to lose from an ill-directed move. The first question is whether one more coordinate update can improve recovery **on exactly the orientations chosen by Truss**. This avoids depending on the selector to recognize a new orientation.

## Energy and movement

Use one continuous empirical potential for a ligand in the receptor. Every term has an analytical gradient. The fitted coefficients multiply integrals of short-range radial functions, with optional angular dependence on the neighboring bonds on either side of a contact. Include both common contact classes and specific pairs. Project the gradient onto movements that conserve bonds and rings. A projection covers the ligand's translation, rotation and allowed torsions. Use the same projection in the fitting loss. Compare the full model with radial terms alone.

Fit the direction of a correction in two ways.

1. Apply paired perturbations to a measured training pose. Include translations, rotations and allowed changes around rotatable bonds. Train the potential to move back toward the measured pose. Include the measured pose itself with zero requested displacement.
2. Use local errors in actual samples from the six unfitted searches. Include only nearby poses and match symmetry-equivalent atom positions. Use both sources together in a third fit.

Each fit can use only the fitting partition allowed by Headwaters. No query used for the measurements may enter the fit producing its correction. The scorer can see only the receptor, initial query, supplied box and proposed coordinates. Keep the full cost below 4,096 coefficients including Truss. Check the analytical derivatives against numerical derivatives, test a global change of coordinate frame and verify the empirical solution in the original dimensions.

## Test the correction

Compare an additional Eddy step to one step and three small steps of each new potential. Keep the clearance correction. Do not rank alternatives with the true distances. Freeze coordinates first, then evaluate geometry with the pinned distance code. Report 1 Å recovery as well as 2 Å. Send the best by 2 Å group average and the best by 2 Å case count to the full physical checks if either exceeds the control in both metrics. Prefer the other metric, fewer coefficients, then lexical order on ties. Retain all geometric rows. A geometric gain alone cannot justify validation.

Any subsequent experiment that uses energy agreement or the direction of motion in a new selector requires its own plan and the same double exclusions as the earlier comparisons. Keep the [Headwaters rules](PLAN.md).
