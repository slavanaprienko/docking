# Almagest · when scoring functions disagree

Pleiades recovered 2,194 valid first poses with its smooth target, up 60 from Truss. Equal weight per protein group gave a smaller gain of 0.61 percentage points. Balance had the strongest group mean among the first five decision rules that use the same final coordinates. Kepler learned which nearby poses to trust. Can the decisions complement each other on an individual case?

## Combine margins, then compare coordinates

Start with the five alternatives available to all three models. Test all three pairs and the full combination. Retrieve the fitted weights under the original five exclusions and require each of the original decisions to match exactly, including the Pleiades decision on nine. The original selector may remain a fallback. Count it in full when used. Give the predictors equal weight. Compare these rules.

* Add differences in score against the original decision. Scale by the existing replacement margins so that each expert can recommend a switch with a relative margin of one.
* Average probabilities across the available orientations. Compare giving the original selection an advantage inside each distribution with a vote with no such advantage.
* Require agreement on the same rival. Compare unanimous decisions with majority decisions for the three-expert combination. Count a disagreement as a vote for keeping the original pose only under the unanimity rule.

Compare the five-alternative restriction with a wider complement. In the latter, allow Pleiades to use all nine and use the previously trained nine-alternative Balance and Kepler fits. Training on any held outcome or fitting new weights to these predictions is forbidden. Count every participating selector, except that a fixed linear combination of exactly the same feature columns could be represented with a single array. Charge the full size here.

## Can a compromise pose help?

The three models can favor nearby orientations. A rival that looks wrong on its own may still predict the direction of the residual displacement. Test that hypothesis by projecting a probability-weighted compromise between the corrected proposals onto the allowed motions of the selected pose. Account for atom symmetries, discount remote modes and preserve bond lengths and rings. Use the same steric clearance check as in the coordinate correction and compare against the unmodified pose. Include a control using the individual smooth score. Count only physically valid recoveries at the same [endpoint](PLAN.md). Freeze all decisions before comparing coordinates with the reference poses. For each starting decision, send the case and group leaders that exceed it on both geometric endpoints at 2 Å to complete physical checks. Report every geometric variant.


### Aphelion

Use three starting decisions. Pleiades can choose from nine poses. Balance and Pleiades can overrule the original selector when they agree within the first five. The last starting decision adds Kepler and allows a majority vote among the first five. Let each participating score distribute a unit vote over the available alternatives by the softmax function. For each starting point, use the mean of these distributions to try two displacements.

1. Discount the vote by the same 1.6 Å Gaussian as the earlier coordinate mean.
2. Concentrate the votes on rivals near the success boundary with a Gaussian of width 0.6 Å around 2 Å. Leave the initial pose its full weight.

Project each displacement either onto the total set of permitted movements, onto rigid movements alone or onto internal rotations with the ligand's center and overall attitude held steady to first order. Test a half and a full step. Include separately the effect of running the clearance correction with no additional movement. Fit no additional parameters. Any selected result that passes the physical comparison must also retain performance at 1 Å to be considered for further development.

