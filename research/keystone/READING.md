# What still belongs in a small empirical docking score?

The [bibliography](references.csv) lists 128 sources published between 1985 and 2026. It includes full titles, journals, links and the hypothesis each paper suggests.

An annotated reading list for [the training study](LITERATURE.md). The practical question is whether a term can distinguish two placements of **the same molecule** in one protein. Ranking different molecules by affinity, identifying actives and recovering the experimental pose are different tasks. Here, a useful pose has to pass a physical check as well as a distance threshold.

I searched by method name and mechanism, including empirical docking scores, atom-pair potentials, docking power, cross-docking, fragment placement, receptor adaptation, ligand strain, explicit and implicit solvent, entropy, hydrogen-bond geometry, macrocycles and systematic docking failures. I used papers and indexed abstracts available through December 2026. The links lead to original sources. This is a targeted review, with partial full-text access. The last column gives a design lesson or a limitation for this study. No published success rate is a matched baseline for our runs.

## 1. Empirical scores and the search they steer

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Böhm (1994), LUDI](https://doi.org/10.1007/bf00126743) | Affinity | Hydrogen bonds, ionic interactions and hydrophobic area vary with a pose. A constant translational penalty cannot rank poses of one ligand. |
| [Rarey (1995), Early flexible docking](https://pubmed.ncbi.nlm.nih.gov/7584452/) | Bound receptor | The ligand geometry can be rebuilt efficiently when the receptor is in its native conformation. Cross-docking introduces a second source of error. |
| [Rarey (1996), FlexX](https://doi.org/10.1006/jmbi.1996.0477) | Incremental construction | Anchor a rigid part of the ligand before extending the rest. Measure how often a mistaken early anchor excludes the experimental orientation. |
| [Welch (1996), Hammerhead](https://doi.org/10.1016/s1074-5521%2896%2990093-9) | Docking and screening | A receptor-derived model of favorable interactions can guide initial placement without fitting to a reference ligand. |
| [Eldridge (1997), ChemScore](https://doi.org/10.1023/a:1007996124545) | Affinity | Keep a small vocabulary of interpretable terms. A stable affinity coefficient still needs a pose test. |
| [Jones (1997), GOLD](https://doi.org/10.1006/jmbi.1996.0897) | Redocking | Test how a fitness function shapes the candidate set as well as how it ranks the final choices. |
| [Wang (2002), X-Score](https://doi.org/10.1023/a:1016357811882) | Affinity and docking | Alternative treatments of hydrophobic contacts can be compared at fixed coordinates. Averaging several similar scores can hide which one helped. |
| [Jain (2003), Surflex](https://doi.org/10.1021/jm020406h) | Docking and screening | Build complementary receptor features, then compare ligand fragments with them. The reported 2.5 Å threshold differs from the 2 Å endpoint here. |
| [Verdonk (2003), GOLD and ChemScore](https://doi.org/10.1002/prot.10465) | Search and rescoring | An energy that helps a search need not be the best final score. Compare both roles separately. |
| [Friesner (2004), Glide](https://doi.org/10.1021/jm0306430) | Pose recovery | Spend the expensive calculation on orientations that survive early filtering. Measure which acceptable poses were already discarded. |
| [Friesner (2006), Glide XP](https://doi.org/10.1021/jm051256o) | Recognition, affinity and screening | A nonpolar group enclosed on multiple sides has a different environment from one on a flat surface. Polar interactions can depend on that enclosure. |
| [Jain (2007), Surflex-Dock 2.1](https://doi.org/10.1007/s10822-007-9114-2) | Docking and screening | Evaluate ring flexibility and intraligand energy together. Check whether a setting needs knowledge of an earlier bound pose. |
| [Huey (2007), AutoDock4 force field](https://doi.org/10.1002/jcc.20634) | Affinity and redocking | Use charge-dependent dehydration and compare bound and unbound states. The choice of internal energy reference matters. |
| [Korb (2009), PLANTS](https://doi.org/10.1021/ci800298z) | Pose prediction | Piecewise contact functions are inexpensive. Test their shape and search budget together. |
| [Krammer (2005), LigScore](https://doi.org/10.1016/j.jmgm.2004.11.007) | Affinity | A few descriptors can summarize contact area and interactions. Check what remains after subtracting each ligand's mean. |
| [Sotriffer (2008), SFCscore](https://doi.org/10.1002/prot.22058) | Affinity | Use an explicit family of hypotheses for intermolecular interactions. Estimate whether each one improves a within-query ranking. |
| [Zheng (2011), LISA](https://doi.org/10.1021/ci2000665) | Affinity including metal sites | Examine metal-specific behavior separately when evaluating a general term for electrostatics. |
| [Zilian (2013), SFCscore with random forests](https://doi.org/10.1021/ci400120b) | Affinity | Results on related complexes and leave-cluster-out results can differ. Follow the clustered evaluation when testing compact alternatives. |
| [Allen (2015), DOCK 6.7](https://doi.org/10.1002/jcc.23905) | Sampling, chemical enrichment and docking | Check metal-containing cases separately. Changes to the search can reduce sampling failures without solving all scoring errors. |
| [Yin (2008), MedusaScore](https://doi.org/10.1021/ci8001167) | Decoy ranking and affinity | Separate fixed van der Waals, solvation and hydrogen-bond terms from a learned weighting. Compare both on identical candidate lists. |
| [McGann (2012), FRED and HYBRID](https://doi.org/10.1007/s10822-012-9584-8) | Cognate docking and screening | A reference ligand or another protein conformation changes what is known about the site. Evaluate any gain under its own input rule. |
| [Ruiz-Carmona (2014), rDock](https://doi.org/10.1371/journal.pcbi.1003571) | Docking and screening | A pharmacophore constraint can bias the search. In a box-only comparison, derive any such preferences from the supplied protein. |
| [Cao (2014), Cyscore](https://doi.org/10.1093/bioinformatics/btu104) | Affinity and compound ranking | Compare surface patches of equal area but different curvature. An affinity result leaves the question of pose ranking open. |
| [Trott (2010), Vina](https://doi.org/10.1002/jcc.21334) | Search and redocking | Smooth steric and contact terms support fast local search. Its ligand-wide flexibility adjustment has a different role from a pose-specific strain cost. |
| [Koes (2013), smina](https://doi.org/10.1021/ci300604z) | Cross-docking and scoring | The custom score improved sampling in cross-docking. Separate entering the pool from reaching first place. |
| [Quiroga (2016), Vinardo](https://doi.org/10.1371/journal.pone.0155183) | Minimization, docking and screening | Test a potential by whether small perturbations relax toward the observed geometry. Correlation with affinity alone is insufficient. |

## 2. Statistical scores and evidence from multiple atoms

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Xie (2010), MotifScore](https://doi.org/10.1186/1471-2105-11-298) | Decoy recognition | Test whether several simultaneous contacts form a coherent arrangement. Fit any frequency on the permitted training examples only. |
| [Muegge (1999), PMF](https://doi.org/10.1021/jm980536j) | Statistical interaction potentials | Distance distributions can encode preferences without affinity labels. A histogram still depends on how the reference distribution is defined. |
| [Gohlke (2000), DrugScore](https://doi.org/10.1006/jmbi.1999.3371) | Pose discrimination | Heavy-atom contact distributions can tolerate small coordinate errors. Compare them with explicitly directed contacts. |
| [Pérez (2001), Potential comparison](https://doi.org/10.1021/jm010141r) | Docking | Control repulsion and dispersion separately before crediting another statistical term. |
| [Mooij (2005), Astex statistical potential](https://doi.org/10.1002/prot.20588) | Docking and enrichment | Target-specific potentials use prior structures. They belong in a different input regime from a single receptor and box. |
| [Huang (2006), ITScore](https://doi.org/10.1002/jcc.20504) | Iterative atomic potentials | Refitting against incorrect poses generated by the current potential can correct recurrent mistakes. Keep each iteration inside the fitting split. |
| [Muegge (2006), PMF04](https://doi.org/10.1021/jm050038s) | Scoring | Changes in atom types and training composition alter performance. Treat a rare contact carefully when a few groups dominate its count. |
| [Neudert (2011), DSX](https://doi.org/10.1021/ci200274q) | Docking and rescoring | Separate torsion, hydration and pair-distance preferences. Their effects can be measured independently. |
| [Fan (2011), PoseScore and RankScore](https://doi.org/10.1021/ci200377u) | Pose and compound ranking | Fit a within-ligand contrast when the desired output is a single pose. Compound ranking has a separate objective. |
| [Masso (2013), Four-body potential](https://doi.org/10.1186/1472-6807-13-s1-s1) | Affinity | Local contact configurations can encode nonadditivity. An affinity result gives little information about pose recovery. |
| [Chen (2019), DLIGAND2](https://doi.org/10.1186/s13321-019-0373-4) | Statistical scoring, docking and screening | Use a geometry-based reference distribution for atomic distances. A published lookup table would introduce external training information. |

## 3. Contact geometry and orientation

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Wu (2012), PRL-Dock](https://doi.org/10.1002/prot.24104) | Rigid and flexible complexes | Hydrogen-bond geometry can constrain a placement. The evaluation selected complexes with an intermolecular hydrogen bond. |
| [Schneider (2013), HYDE](https://doi.org/10.1007/s10822-012-9626-2) | Dehydration, redocking and screening | Estimate dehydration costs together with the compensation supplied by hydrogen bonding. An isolated short distance omits the cost of losing partners. |
| [Lindblom (2014), Directional contacts](https://doi.org/10.1016/j.jmgm.2014.07.010) | Affinity | Local electronic environment and approach direction can distinguish apparently equivalent heavy-atom distances. |
| [O'Meara (2015), Rosetta hydrogen bonds](https://doi.org/10.1021/ct500864r) | Protein geometry and decoy discrimination | Measure donor approach, acceptor orientation and electrostatics jointly. The paper does not test this cross-docking protocol. |
| [Liu (2013), XBPMF](https://doi.org/10.1007/s00894-013-2005-7) | Halogen bonding | Empirical and distribution-based halogen terms offer separate checks on the same directional contact. |
| [Koebel (2016), VinaXB](https://doi.org/10.1186/s13321-016-0139-1) | Halogen bonding | An angle-sensitive term for halogen donors is worth testing only if enough independent examples show this geometry. |
| [Santos-Martins (2014), AutoDock4Zn](https://doi.org/10.1021/ci500209e) | Zinc redocking | Favorable metal distance alone does not establish coordination. Check the identity of the ion and the directions already occupied. |
| [Brylinski (2018), Aromatic contacts](https://doi.org/10.1111/cbdd.13084) | Crystal and predicted geometries | Use ring separation, normal angle and lateral offset to distinguish edge-to-face and displaced parallel contacts. |
| [Du (2012), Cation–π potential](https://doi.org/10.1002/jcc.21951) | Protein modeling | Use charge-to-ring distance and approach angle together. This is a functional form to test in docking. |
| [Kumar (2018), Cation–π context](https://doi.org/10.1039/c7sc04905f) | Protein–ligand structures and quantum calculations | Distinguish arginine and lysine environments. Screening by solvent can change their relative importance. |
| [Liu (2020), Cation–π pair corrections](https://doi.org/10.1021/acs.jctc.0c00637) | Force-field calibration | Test whether a small pair correction can approximate anisotropic preferences. A fit to interaction energies still needs a pose test. |
| [Poelman (2026), Cation–π geometry](https://doi.org/10.1111/febs.70750) | Structural analysis and quantum chemistry | An intrinsic energy optimum may be uncommon in proteins. Penalize implausible geometry and examine competing interactions. |
| [Coventry (2021), Buried unsatisfied sites](https://doi.org/10.1371/journal.pcbi.1008061) | Protein side-chain design | A penalty for a missing hydrogen-bond partner can be approximated with pair terms. Test the change on binding, including contacts to other residues. |
| [Radoux (2016), Fragment hotspot mapping](https://doi.org/10.1021/acs.jmedchem.5b01980) | Experimental fragment placement | A receptor-only map can reward occupation of complementary polar and apolar sites. Avoid choosing the best map using the query crystal pose. |
| [Jacquemard (2019), Fragment binding modes](https://doi.org/10.1186/s13321-019-0346-7) | Reference-guided cross-docking | A known ligand supplies orientation information unavailable here. Its success is a reason to test reference-free alternatives separately. |
| [Jiang (2015), DOCK pharmacophore matching](https://doi.org/10.1021/jp506555w) | Pose, cross-docking and screening | Matching to a reference can aid placement. Our harder question is whether the protein alone identifies the required contact sites. |
| [Kurkinen (2019), Negative images](https://doi.org/10.1021/acs.jcim.9b00383) | Screening | Complementarity to empty pocket volume is inexpensive to score. Broad screening performance does not show that individual poses improve. |

## 4. Solvent, charge compensation and water

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Morreale (2007), Implicit solvent](https://doi.org/10.1002/prot.21269) | Electrostatic energies | Separate direct attraction from the desolvation costs for both partners. Agreement with a continuum calculation is different from accurate pose selection. |
| [Huggins (2011), Water placement](https://doi.org/10.1093/protein/gzr036) | Hydrogen bonds and energetic predictions | Test a proposed bridging water against the best competing direct bond. Penalize water sites that cannot complete the required geometry. |
| [Ross (2012), WaterDock](https://doi.org/10.1371/journal.pone.0032036) | Water locations and displacement | Consider retention and displacement as alternatives for a predicted water site. Check the result against a control without predicted waters. |
| [Kumar (2013), CSARdock waters](https://doi.org/10.1021/ci400052w) | Pose prediction | Selected waters helped some docking protocols. The system, ligand chemistry and selected score affected the outcome. |
| [Forli (2012), Hydrated docking](https://doi.org/10.1021/jm2005145) | Pose recovery | A ligand-associated water may be retained or displaced. Those states have different scores and cannot be counted simultaneously. |
| [Hu (2014), WATsite](https://doi.org/10.1002/jcc.23616) | Hydration thermodynamics | A receptor-only hydration map could be reused. Computing hydration free energies by simulation would have to be included in timing. |
| [Illingworth (2008), Polarization in docking](https://doi.org/10.1021/jp710169m) | Small docking study | Polarized charges sometimes helped the dominant cluster while the lowest-energy pose remained inaccurate. |
| [Liu (2013), Water and polarization](https://doi.org/10.1021/ci400067c) | Binding affinity | Test polarization together with retained water bridges. Improvements in MM/PBSA affinity estimates need a separate pose test. |
| [Duan (2020), Polarizable bonds](https://doi.org/10.1039/d0ra01483d) | Hydrogen bonding and geometry | A local response along a bond direction may distinguish orientations with similar point-charge attraction. |
| [Willow (2020), Ligand polarization](https://doi.org/10.1039/d0cp00376j) | Electronic structure in experimental complexes | Test a regularized local field as a polarization proxy. Keep a desolvation term in the comparison to expose double counting. |
| [Greenidge (2014), MM-GBSA](https://doi.org/10.1021/ci5003735) | Reranking | Rerank distinct orientations. Energy can vary substantially within a single RMSD cluster. |
| [Uehara (2016), AutoDock-GIST](https://doi.org/10.3390/molecules21111604) | One-target study | Displacing an unfavorable water can matter. The evidence comes from one receptor system, with a simulation-derived grid. |
| [Nittinger (2019), Water prediction](https://doi.org/10.1007/s10822-019-00187-y) | Structures and potency changes | A correct water location need not imply an accurate free energy of displacement. |
| [Smith (2022), PlaceWaters](https://doi.org/10.1371/journal.pone.0269072) | Placement and docking | Predict plausible bridges before rescoring. An improvement in predicted water locations need not improve ligand sampling. |
| [Corbeil (2012), Preparation sensitivity](https://doi.org/10.1007/s10822-012-9570-1) | Redocking | Missing waters and preparation differences changed docking outcomes. Require one common input policy. |
| [Englebienne (2009), Flexible solvated receptors](https://doi.org/10.1021/ci8004308) | Pose scoring | Water inclusion had little effect in this study. Inspect which complexes gained and lost, and whether the score just duplicates the existing one. |

Two physical reference models informed the local solvent approximation. [Hawkins, Cramer and Truhlar (1995)](https://doi.org/10.1016/0009-2614%2895%2901082-K) derive pairwise descreening. [Onufriev, Bashford and Case (2004)](https://doi.org/10.1002/prot.20033) discuss a modified generalized Born model. The [OpenMM implementation](https://github.com/openmm/openmm/blob/master/wrappers/python/openmm/app/internal/customgbforces.py) provides an explicit reference for the functional forms. The local approximation tested here uses its own charges, truncation and scaling.

## 5. Flexibility, preorganization and strain

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Klebe (1997), Binding energetics](https://doi.org/10.3109/10799899709036621) | Physical interpretation | A preorganized group and an equally well packed, strongly constrained group pay different costs on binding. |
| [Erickson (2004), Ligand and protein flexibility](https://doi.org/10.1021/jm030209y) | Cross-docking and redocking | Measure the change attributable to receptor conformation. A ligand-only solution has limits in a distorted site. |
| [Lee (2007), Hierarchical physical scoring](https://doi.org/10.1021/ct6003406) | Pose recovery | Refinement and molecular mechanics rescoring can rescue poses on a small conventional set. Charge each additional stage to the same runtime budget. |
| [Lee (2008), Conformational freedom](https://doi.org/10.1002/prot.21844) | Rescoring | Assess whether very tight fits sacrifice mobility. The number of nearby optimizer outputs alone is an unreliable entropy estimate. |
| [Jain (2009), Pocket adaptation](https://doi.org/10.1007/s10822-009-9266-3) | Cross-docking | Multiple receptor conformations and local adaptation can help. Compare the single-structure option separately since additional structures alter the inputs. |
| [Lippert (2009), Polar hydrogens](https://doi.org/10.1186/1758-2946-1-13) | Hydrogen placement | Local networks constrain side-chain flips and proton orientations. Alternate assignments should pay for any lost intraprotein contacts. |
| [Combs (2013), RosettaLigand](https://doi.org/10.1038/nprot.2013.074) | Comparative modeling protocol | Treat receptor uncertainty as a modeling choice. Separate the cost and benefit of alternate protein models from ligand sampling. |
| [Ravindranath (2015), AutoDockFR](https://doi.org/10.1371/journal.pcbi.1004586) | Side-chain flexibility and cross-docking | Score the cost of moving the protein as well as the ligand contact gained. A large number of rotamers can make search harder. |
| [Li (2015), Flexible loops](https://doi.org/10.1007/s00894-015-2834-7) | Cross-docking | Local backbone motion can matter when moving side chains alone cannot open a site. The reported tests are small. |
| [Nivedha (2014), Carbohydrate torsions](https://doi.org/10.1002/jcc.23517) | Pose ranking | Chemically specific torsion penalties help in this specialized setting. Do not apply a single torsion rule to unrelated bonds. |
| [Procacci (2016), Rigid-rotor and oscillator entropy](https://doi.org/10.1002/jcc.24397) | Thermodynamic model | Approximate entropy changes depend on the reference state and treatment of low-frequency modes. |
| [Anighoro (2016), Precomputed macrocycle ensembles](https://doi.org/10.1007/s10822-016-9973-5) | Macrocycle placement | An alternate intact shape can be decisive. Score complementarity to the receptor as well as free-ligand plausibility. |
| [Ugur (2019), Macrocycle simulation](https://doi.org/10.1007/s00894-019-4077-5) | Conformation and pose prediction | Evaluate whether a free-ligand ensemble contains a viable bound geometry before spending more CPU time on docking. |
| [Kotelnikov (2020), Template-based macrocycles](https://doi.org/10.1007/s10822-019-00257-1) | Blind challenge | A template can constrain the core while the rest moves. This is a separate regime from the box-only tests. |
| [Wang (2020), ETKDG for rings](https://doi.org/10.1021/acs.jcim.0c00025) | Conformer generation | Use ring-specific torsion and distance constraints. Check how much additional diversity survives local ligand minimization. |
| [Holcomb (2022), Flexible macrocycles](https://doi.org/10.1017/qrd.2022.18) | Ring sampling | Closure constraints allow movement beyond acyclic torsion changes. Compare with intact ring generation at the same number of starts. |
| [Xu (2022), Failure analysis](https://doi.org/10.1021/acsomega.2c05826) | Docking | Inspect cases where torsions prevent any good pose before expanding the energy model. |

## 6. Which evidence transfers?

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Warren (2006), Comparative assessment](https://doi.org/10.1021/jm050362n) | Poses, enrichment and affinity | Success depends on the endpoint and target. Report each endpoint separately. |
| [Huang (2010), Scoring review](https://doi.org/10.1039/c0cp00151a) | Evaluation protocols | Distinguish scoring power from the ability to discriminate near-native poses. |
| [Zhong (2010), Rescoring review](https://pubmed.ncbi.nlm.nih.gov/20443166/) | Pose ranking | Identify the information added by a second score before combining it with the first. |
| [Brozell (2012), DOCK 6](https://doi.org/10.1007/s10822-012-9565-y) | Generation and ranking | Report whether the engine sampled a good pose and whether it recognized one. A different receptor can change both. |
| [Pason (2016), Empirical scoring review](https://doi.org/10.1002/minf.201600048) | Affinity | Linear and more flexible affinity models have different failure modes. Parameter count alone cannot establish generalization. |
| [Zhenin (2018), Simple energy rescoring](https://doi.org/10.1007/s10822-018-0155-5) | Compound ranking | Use a consistent treatment of ligand and receptor strain. An active-compound comparison cannot establish pose accuracy. |
| [Guedes (2018), Empirical score review](https://doi.org/10.3389/fphar.2018.01089) | Structure-based screening | Separate the hypotheses behind solvent, entropy and electronic terms. Test each with one common input policy. |
| [Su (2019), CASF-2016](https://doi.org/10.1021/acs.jcim.8b00545) | Docking power on supplied poses | An entry in a decoy set is different from a pose generated by an end-to-end search. |
| [McNutt (2021), GNINA 1.0](https://doi.org/10.1186/s13321-021-00522-2) | Docking and rescoring | A separate ranker can help. Flexible docking gave mixed results. Neither the weights nor the neural architecture are used here. |
| [Bender (2021), Large-scale docking guide](https://doi.org/10.1038/s41596-021-00597-z) | Virtual screening | Check inputs, charge states and controls. Screening enrichment cannot substitute for first-pose recovery. |
| [Zheng (2022), OnionNet-SFCT](https://doi.org/10.1093/bib/bbac051) | Scoring correction | Learn a correction for errors of the base score. Evaluate with errors produced by that score on held-out inputs. |
| [Buttenschoen (2024), PoseBusters](https://doi.org/10.1039/d3sc04185a) | Geometry and physical checks | Count success only if a single pose satisfies both requirements. An accurate center can hide a distorted ligand. |
| [Bae (2025), DENOISer](https://doi.org/10.1021/acs.jctc.4c01373) | Pose ranking and cross-docking | Physical information and agreement between predictions can both matter. Test them on identical candidate sets. |
| [Xie (2025), LeScore](https://doi.org/10.1007/s00894-025-06328-5) | Affinity and screening | A compact regression can combine interaction terms. Its reported correlations give no direct estimate of within-query ranking. |
| [Xue (2025), FeatureDock](https://doi.org/10.1038/s44386-025-00005-6) | Learned local environments | Ask whether explicit chemical features can supply orientation information. This work provides no non-neural baseline for our protocol. |

## 7. Recent tests that change the interpretation

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Lai (2026), Force-guided generation](https://doi.org/10.1186/s13321-026-01198-2) | Generation and physical quality | A better internal energy or Vina score does not establish improved cross-docking geometry. |
| [Medel-Lacruz (2026), Hydropathic descriptors](https://doi.org/10.1038/s44386-026-00048-3) | Decoy discrimination | Test polar and apolar complementarity together with ligand stress. Classifying supplied alternatives can be easier than finding one. |
| [Truong (2026), NextTopDocker](https://doi.org/10.1021/acs.jmedchem.6c01143) | Docking power and validity | Judge raw poses and downstream correction separately. Input pose generation can determine the apparent strength of a ranker. |
| [Suri (2026), Cavity topology](https://doi.org/10.1039/d6ra05440d) | Cross-docking versus redocking | The effect of confinement depends on the system. Stratify by group and exposure before treating an open pocket as intrinsically difficult. |
| [Herbst (2026), Molecular dynamics](https://doi.org/10.1002/cmdc.70567) | Pose stability | An incorrect pose can remain metastable. Stability is one source of evidence, never a correctness label. |

## 8. Orientation and fragment placement

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Goodford (1985), GRID](https://doi.org/10.1021/jm00145a002) | Probe mapping | Map donor, acceptor and hydrophobic probe energies before docking. Compare local energy minima with a fit based on distance alone. |
| [Deng (2004), SIFt](https://doi.org/10.1021/jm030331x) | Interaction fingerprints | Cluster poses by the protein contacts they make. Similar centroids can conceal reversed orientations. A box-only method must compare its own proposals without a crystal fingerprint. |
| [Brenke (2009), FTMap](https://doi.org/10.1093/bioinformatics/btp036) | Probe clustering | A site supported by several independent probe types can be more informative than the deepest minimum for a single probe. Test that distinction on the same set of poses. |
| [Hu (2013), Protein pharmacophores](https://doi.org/10.1021/ci400143r) | Site definition | How the receptor sites are constructed affects which known contacts they recover. Measure contact coverage on the training folds before interpreting an assignment score. |
| [Hu (2014), PharmDock](https://doi.org/10.1186/1758-2946-6-14) | Placement and scoring | Separate placing the ligand by matching protein features from the empirical optimization that follows. Test ranking first so a new search cannot obscure the effect. |
| [Chachulski (2020), LEADS-FRAG](https://doi.org/10.1021/acs.jcim.0c00693) | Fragment redocking | Compare the best available pose to the selected pose for small ligands. The published geometry threshold and the protein preparation differ from this cross-docking task. |
| [Herbst (2024), Fragment docking](https://doi.org/10.1002/ardp.202400061) | Single-protein study | Even on one protein, fragment recovery varies with ligand properties. Use the small-ligand subset as a diagnostic and report how many distinct protein groups support the result. |

## 9. Water retention and replacement

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Verdonk (2005), Water in GOLD](https://doi.org/10.1021/jm050543p) | Explicit water | Treat retention and displacement as alternatives and charge a cost for retaining water. Predicting water occupancy correctly can yield only a small improvement in pose quality. |
| [Raman (2013), SILCS](https://doi.org/10.1021/ci4005628) | Fragment occupancy | Use separate spatial distributions for polar and apolar probes. Overlap with known functional groups and prediction of binding affinity answer different questions. |
| [Murphy (2016), WScore](https://doi.org/10.1021/acs.jmedchem.6b00131) | Flexible water | The method changes hydration, receptor ensembles and strain together. Test water on fixed candidates to isolate its contribution and distinguish predicted geometry from measured water thermodynamics. |
| [Sridhar (2017), WaterDock 2.0](https://doi.org/10.1371/journal.pone.0172743) | Solvent placement | Account for ligand functional groups when checking candidate water sites. A high recovery of water positions can still leave many false positive sites. |
| [Yoshidome (2020), 3D-RISM hydration](https://doi.org/10.1002/jcc.26406) | Protein-only solvent map | Ask whether a ligand polar atom replaces a well-supported water site or simply buries surface. A cheap spatial proxy omits the solvent distribution computed by 3D-RISM. |
| [Almena Rodriguez (2025), Frag2Lead](https://doi.org/10.1021/acs.jcim.5c02352) | Fragment cross-docking | The useful solvent model varied by target and docking program. Separate small ligands from larger ones and compare direct contacts with a retained-water alternative. |

## 10. Pose clusters, entropy and consensus

| Source | Study | Implication for a small pose score |
|---|---|---|
| [Paul (2002), ConsDock](https://doi.org/10.1002/prot.10119) | Consensus over clusters | Build families of poses within each method before counting agreement between methods. A long list of duplicates should count once. |
| [Ruvinsky (2005), Translation and rotation](https://doi.org/10.1002/jcc.20246) | Cluster extent | Measure freedom to turn separately from freedom to translate. A pose can have a precise center and a poorly determined orientation. |
| [Ruvinsky (2007), Binding entropy](https://doi.org/10.1002/jcc.20580) | Eleven scoring functions | Vary the clustering radius and the minimum occupancy. A geometric threshold can change the apparent advantage of a score. |
| [Chang (2008), Local binding wells](https://doi.org/10.1002/jcc.20936) | Repeated docking | Compare cluster size, spread and direct sampling around a proposed minimum. This study of one enzyme motivates a control for how many times the optimizer visits a pose. |
| [Plewczynski (2011), VoteDock](https://doi.org/10.1002/jcc.21642) | Seven programs | Separate agreement on geometry from agreement on affinity. For one engine, compare independent searches with different starting shapes. |
| [Bottegoni (2012), Conformational clustering](https://doi.org/10.1007/978-1-61779-465-0_12) | Methods chapter | Clustering simplifies interpretation. Check whether the representative chosen for each cluster kept the unusual contact pattern that matters. |
| [Houston (2013), Consensus docking](https://doi.org/10.1021/ci300399w) | Predicted positions | Compare agreement between multiple methods with repeated runs of a single method. Repeated errors from the same score can look like consensus. |
| [Plewczynski (2014), HarmonyDOCK](https://doi.org/10.1089/cmb.2009.0111) | Choice of candidates | Identify which predictions enter a consensus. Filtering by the original scores before comparison can amplify the same biases twice. |
