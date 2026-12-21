# Does internal strain explain the flexible screening result?

Weighting rigid and flexible contact scores by estimated strain retrieved
178 actives in the first 1% across nine assays. Equal weighting retrieved
177. The adjustment gained four hits and lost three, a net change of one
(95% interval 0 to +3 in 10,000 paired resamples of the eight proteins).
VDR accounted for the net gain. The first 0.1% lost one hit. We retained
the existing default.

| Signal added to ligand rank | Hits at 0.1% | Hits at 1% |
|---|---:|---:|
| None | 25 | 171 |
| Rigid contacts | 23 | 177 |
| Flexible contacts | 24 | 172 |
| Equal contact blend | 23 | 177 |
| Strain-weighted contact blend | 22 | 178 |
| Shuffled weights | 23 | 175 |
| Direct penalty on flexible contacts | 24 | 170 |
| Equal energy blend | 26 | 172 |
| Strain-weighted energy blend | 25 | 176 |

## Diagnostic

For each of the 8,997 prepared entries in the [flexible search](FLEX_SCREEN.md)
we compared the lowest-scoring flexible pose with its starting conformer.
We used RDKit 2023.09.5 MMFF94s with fixed heavy atoms and minimized
hydrogens. We aligned each flexible pose to its input before adding
hydrogens. Without alignment the 167 no-rotor controls showed apparent
energy changes up to 3.23 kcal/mol. With alignment the largest absolute
difference was below 0.00004 kcal/mol. This correction preceded the
validation label join.

Among 8,830 entries with rotors, median energy increased by 15.05 kcal/mol
and 3,604 increased by more than 20 kcal/mol. This is an isolated-molecule
estimate for one saved pose and one starting conformer. Hydrogen placement
and local minima can affect the result. It does not measure binding free
energy or the strain of all eight placements used for ranking.

The flexible share was exp(−max(energy change, 0)/5) with energies in
kcal/mol. We interpolated the standardized residuals from the matched
searches before applying the same ligand ranking rule. Secondary controls
permuted weights within assays or subtracted positive strain divided by
ten, capped at two residual units. All nine failed preparations remained
at their original positions. This is an exploratory comparison on previously
studied validation data.

Run `python -m benchmarks.gpu.check_strain` to audit the [assay results](strain_screen.csv).
Added and lost counts are relative to equal contact weighting.
`python -m benchmarks.gpu.strain_order LIBRARY BANK RIGID FLEX STRAIN OUT`
uses the private ranking archive, prepared bank, two results directories,
and per-assay arrays with ids and delta from
`fixed_dock.gpu.strain.strain_delta`. The prediction manifest SHA-256 was
`94a1ae2511ccfb94e69d056ff034e3f91ef5c0e87efd1433525a15d14f254423`.
