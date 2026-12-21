# What holds the follower together?

A hydrogen from the rim of the sixteen-tooth follower comes within 1.30 Å of another carbon on its own bushing. In [the flexible transmission tests](motion.md#separating-the-contacts-before-heating), a nearby carbon edge stretched past the tracking cutoff during heating. The gear teeth were not yet driving the other rotor. This check asks whether a second force model would leave the short contact alone.

[Force calculations](#measuring-forces) · [Cheaper models](#how-well-do-cheaper-models-reproduce-these-forces) · [Language model](#test-the-placement-model) · [Move one atom](#does-a-small-move-lower-the-energy) · [Electronic occupations](#sensitivity-to-orbital-occupations)

**Training coverage.** Of more than 32 million hydrogen sites in the AtomPile Carbon training split, [57 match either compressed local triangle](data.md#what-the-search-found) within 0.05 Å per edge. The [wider scan](data.md#what-changes-when-other-elements-are-allowed) adds 225 matches from structures that include elements beyond carbon and hydrogen. None of those 282 sites match all eight neighbor radii to the same tolerance. The science prompts used for fitting refer to none of those geometries.

## Inspect a site

[Inspect the contacts and drag each hydrogen](../examples/contacts/forces.html). Switch between the two preparations, both original sites and three fragment sizes. The plot uses only the measured displacements. Choose *Energy* for the cost of the move or zoom in to see how little the hydrogen has to move to change the classical force. The rightmost column stays blank where the electronic reference failed verification.

The [examples](../examples/contacts/) are plain XYZ files in Å. `damped` and `opened` refer to two independently relaxed preparations of the same intact 15,824-atom machine at 691 ps. All indices start at zero. The source concatenates the S8 and S16 rotors. Local indices refer to one capped 57-atom fragment. Each contains 32 original sites and 25 new boundary hydrogens.

| Source H, rim C, bushing C | Local H, rim C, bushing C | Compressed geometry | After opening |
| --- | --- | --- | --- |
| 15558, 5632, 5373 | 28, 20, 7 | [damped](../examples/contacts/h15558-2-damped.xyz) | [opened](../examples/contacts/h15558-2-opened.xyz) |
| 15703, 5637, 4606 | 31, 21, 5 | [damped](../examples/contacts/h15703-2-damped.xyz) | [opened](../examples/contacts/h15703-2-opened.xyz) |

After [installation](../README.md#try-it), inspect both H environments on a CPU.

```sh
for state in damped opened
do
  file="examples/contacts/h15558-2-$state.xyz"
  nanollm query "$file" --center 28 --task shell --cutoff 1.65
  nanollm query "$file" --center 28 --task angle
done
```

The hydrogen has two listed neighbors inside 1.65 Å in the damped pose and one after opening. The angle between the first two neighbors changes from 143.05° to 60.84°. The second-nearest atom changes identity. A distance threshold alone cannot tell which sites are bonded.

The command prints a model-ready prompt, neighbor indices, the action menu and any known reference. Only the prompt reaches the model. It contains at most eight offsets within 5 Å, rounded to 0.001 Å. Shell counts apply only to the listed neighbors. Geometry references use the full precision of the file. `near_boundary` flags an angle within one degree or a distance within 0.005 Å of a decision threshold. A question marked `species` hides the center symbol. It also accepts a literal `?` at that site in the input XYZ. Do not use this reader for crystals with periodic neighbors, trajectories, or extended XYZ.

Use the [placement adapter](training.md#using-an-adapter) with the full local backbone to add predictions. Without `--adapter` the command makes no model calls. The force question asks for the largest signed Cartesian component of the total force on the selected atom. The six options do not encode a magnitude, bond order or radial projection.

```sh
file=examples/contacts/h15558-2-damped.xyz
nanollm query "$file" --center 28 --task species --choices H C N O --adapter artifacts/snapshots/v1/nanollm
nanollm query "$file" --center 28 --task force --method 'PBE-D3(BJ)/def2-SVP' --adapter artifacts/snapshots/v1/nanollm --rotations 24
```

`--rotations 24` scores every proper signed axis permutation in the same neighbor order. It maps force directions back to the file axes before averaging conditional probabilities. `agreeing_views` counts individual top choices matching the ensemble. `mean_legal_mass` is the average unconstrained probability of emitting any menu token. A confident choice after constraining the response can coexist with very little probability on the whole menu.

## Extracting the contacts

Start with the [damped](motion.md#sensitivity-to-the-path-of-relaxation) and [opened](motion.md#separating-the-contacts-before-heating) receipts for `trim_league_uncut`. Use the intact member of the pair so that the index mapping is direct. Verify the pair checksum, relaxation, force field, clock and coordinates before using them. Keep these diagnostics outside training, selection and mechanical scoring.

Grow one, two or three carbon-bond shells around the rim and bushing carbons together. Include shared outside neighbors until no two boundary cuts point to the same outside atom. Where needed, include nearby atoms to give the trivalent sites a possible pairing. Keep attached hydrogen atoms. Cap each cut edge in its original direction with a new hydrogen at 1.095 Å. Check valences against the input graph, even electron count, cap overlaps and the center mapping. This yields C₁₂H₁₈, C₂₇H₃₀ and C₆₃H₅₂. This construction tests sensitivity to a finite boundary. A matching of trivalent sites does not establish the electronic state.

## Measuring forces

Each calculation uses the same fixed coordinates for a given fragment and preparation, without periodic images. The positive direction points **from the bushing carbon toward the hydrogen**. A positive projection would push the H away from the bushing if all other coordinates were held fixed.

- AIREBO uses the [same LAMMPS potential](motion.md#static-force-convergence) as the flexible calculation. Save the full-machine force as well as the capped result.
- GFN2-xTB uses the [tblite interface](https://tblite.readthedocs.io/en/latest/api/python.html) at accuracy 0.1.
- [Restricted Kohn–Sham PBE](https://pyscf.org/user/dft.html) uses def2-SVP, [density fitting](https://pyscf.org/user/df.html) with def2-universal-jfit, grid level 1, a 10⁻⁹ Hartree energy tolerance and a 150-cycle limit. Include the moving-grid term in the [analytic gradient](https://pyscf.org/pyscf_api_docs/pyscf.df.grad.html). Add the pairwise [D3(BJ) energy and gradient](https://dftd3.readthedocs.io/en/latest/api/python.html) with PBE parameters and no three-body term. Repeat the 57-atom calculation on grid 2.

If the standard iteration fails, retain the failed attempt in the experiment log and repeat the same geometry with a 0.12 Hartree level shift, a 16-vector DIIS history, a 10⁻¹¹ Hartree energy threshold and a 10⁻⁶ orbital-gradient threshold. Require a final unshifted calculation and an independent unshifted orbital-gradient norm of at most 10⁻⁴. Store this norm and the solver settings with each retry. Convergence alone does not establish that a solution is the lowest-energy one.

For 115 atoms the shifted iteration still oscillated on several fragments. We also tried [second-order SCF](../scripts/cluster_newton.py) at the same geometry, functional, basis and final grid. Start with 12 iterations at grid level zero and a 0.35 Hartree level shift. Pass only the initial orbitals and occupations to the Newton solver. After convergence recompute the energy, orbital-gradient norm and gap without any shift. Require agreement to 10⁻⁸ Hartree, norm at most 10⁻⁴ and a positive gap. To qualify this route we repeated the 30-atom damped H15558 calculation at −0.15 Å. Compared with its independently converged shifted result, the energy differed by 2.57 × 10⁻⁹ eV and the largest force component discrepancy was 0.0000681 eV/Å.

The two electronic methods assume a neutral singlet. Reject unconverged, nonfinite or mismatched calculations. Convert gradients to forces by changing the sign and multiplying by the energy of one Hartree in eV divided by the Bohr radius in Å. Check that the net force on each isolated fragment is below 0.005 eV/Å.

Displace only H, from −0.18 to +0.18 Å, at 51 offsets per curve. Recompute the AIREBO and xTB forces and potential energies at each point. Record energy relative to zero displacement separately for each method. The best sampled point can be an endpoint. An endpoint does not establish a stationary point. Use [E(−h) − E(+h)] / (2h) to verify the central projection. Use h = 0.002 Å for electronic calculations and 0.00001 Å for AIREBO to resolve the narrow response around 1.30 Å. Reject discrepancies above 0.005 eV/Å.

At the first compressed H, a +0.01 Å displacement gave opposite energy changes in AIREBO and xTB. Adding direct electronic calculations on that basis makes this an exploratory follow-up. For both 30- and 57-atom fragments, repeat both contact sites and both preparations at ±0.01, ±0.05, ±0.10, ±0.15 and ±0.18 Å. Compute a fresh PBE-D3(BJ) energy and gradient for each displacement. Use the already computed energy and force at zero. Keep these sparse points separate from the denser scans.

## What changes with the basis?

The four 57-atom fragments let us change the electronic calculation while leaving the boundary and atomic coordinates fixed. Each entry is the force on H projected along the bushing-carbon to H direction in eV/Å. All PBE columns include D3(BJ). The last three columns use the same density fitting basis.

| Source H | Preparation | AIREBO | GFN2-xTB | SVP, grid 1 | SVP, grid 2 | TZVP, grid 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 15558 | Damped | −0.011 | +2.833 | +3.688 | +3.696 | +3.766 |
| 15703 | Damped | −0.009 | +2.809 | +3.656 | +3.667 | +3.733 |
| 15558 | Opened | −0.018 | −2.372 | −2.243 | −2.238 | −2.193 |
| 15703 | Opened | −0.018 | −2.386 | −2.256 | −2.249 | −2.208 |

Changing the integration grid shifts the projection by at most 0.011 eV/Å. Enlarging the orbital basis from def2-SVP to def2-TZVP changes it by at most 0.078 eV/Å. The sign is stable in both tests. This leaves the fragment boundary, electronic state and exchange-correlation approximation as separate sources of uncertainty. The 30-atom boundary alone changes the damped PBE result at H15703 by 0.305 eV/Å and changes the sign of the much smaller damped classical projection. Neither boundary supplies a force measurement for the complete rotating machine.

## What changed at 0.01 Å?

Move the hydrogen **away** from the bushing carbon by 0.01 Å. The table gives E(+0.01 Å) − E(0) in eV, with all other sites fixed, for the 30-atom boundary.

| Original H | Preparation | AIREBO | GFN2-xTB | PBE-D3(BJ) |
| --- | --- | ---: | ---: | ---: |
| 15558 | Damped | +0.18932 | −0.02688 | −0.03574 |
| 15703 | Damped | +0.18939 | −0.02484 | −0.03265 |
| 15558 | Opened | −0.00326 | +0.02343 | +0.02192 |
| 15703 | Opened | −0.00329 | +0.02373 | +0.02231 |

The two electronic methods agree on the sign of this energy change. AIREBO gives the opposite sign for both 30-atom preparations. The classical force at zero for the compressed fragment actually points away from the bushing. The energy rises sharply within the first 0.01 Å. A centered finite difference at 0.00001 Å agrees with the analytic force. This resolves the apparent sign inconsistency at the origin.

On this smaller boundary the lowest sampled PBE energy for the compressed sites occurs at +0.15 Å, 0.323 and 0.283 eV below the respective starting points. At the opened sites the minima fall on the −0.18 Å boundary of the scan. These displacement energies compare nearby locations of one hydrogen in the same frozen fragment. The surrounding atoms and caps differ between preparations. They cannot determine which complete machine has lower energy or what rate a transition would have at 300 K.

Increasing the boundary to **57 atoms** gives the following changes for the same 0.01 Å displacement, in eV.

| Original H | Preparation | AIREBO | GFN2-xTB | PBE-D3(BJ) |
| --- | --- | ---: | ---: | ---: |
| 15558 | Damped | +0.18992 | −0.02768 | −0.03595 |
| 15703 | Damped | +0.18999 | −0.02744 | −0.03565 |
| 15558 | Opened | +0.00481 | +0.02423 | +0.02291 |
| 15703 | Opened | +0.00483 | +0.02438 | +0.02304 |

Now all three methods agree on the direction of the change at the opened contact. At the compressed contact the strong disagreement persists. For both compressed sites GFN2-xTB and PBE give their lowest sampled energy at +0.15 Å. With PBE the gains there were 0.322 and 0.320 eV. At the same sites the lowest sampled AIREBO energy was at zero displacement. An optimizer using only that force field has a reason to preserve a contact that both electronic methods would relieve.

[The full report](../reports/contacts.json) records the input and result digests, finite differences and 88 PBE measurements on the two retained boundaries. [The force comparison](../reports/fragment-forces.json) also scores the other native sites.

## Reproduce

Use the existing project environment for the geometry, simulator and Parquet checks. The electronic solvers use a different environment. Use Bash here. Each converged result has an input signature so an interrupted calculation can resume.

```bash
sh scripts/shared-lammps.sh
export PYTHONPATH=$PWD/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
.venv/bin/python scripts/cluster_geometries.py
.venv/bin/python scripts/contact_xyz.py
.venv/bin/python scripts/cluster_line.py airebo

uv venv --python .venv/bin/python .local/electrons
py=.local/electrons/bin/python
uv pip install --only-binary :all: --python "$py" -r configs/electrons.txt
all=(h{15558,15703}-{1,2,3}-{damped,opened})
core=(h{15558,15703}-2-{damped,opened})
"$py" scripts/cluster_energy.py xtb "${all[@]}" --differences
"$py" scripts/cluster_line.py xtb
"$py" scripts/cluster_energy.py pbe h{15558,15703}-1-{damped,opened} --differences
"$py" scripts/cluster_energy.py pbe "${core[@]}" --differences
"$py" scripts/cluster_energy.py pbe "${core[@]}" --grid 2
"$py" scripts/cluster_energy.py pbe "${core[@]}" --basis def2-tzvp
"$py" scripts/cluster_retry.py --profile 1
"$py" scripts/cluster_retry.py --profile 2
```

For the largest fragments keep the original input index. Use separate directories for any alternative solver. A stalled iteration contributes no result. The 30-atom control must precede the Newton calculations.

```bash
mkdir -p runs/electrons-shifted
cp -R runs/electrons/inputs runs/electrons-shifted/
"$py" scripts/cluster_retry.py --root runs/electrons-shifted --center h15703-3-damped
"$py" scripts/cluster_newton.py --control
"$py" scripts/cluster_newton.py --keys h15558-3-opened h15558-3-damped h15703-3-opened
cp runs/electrons-newton/control.json runs/electrons/newton-control.json
for source in runs/electrons-{shifted,newton}
do
  cp -n "$source"/pbe-def2-svp-1/h*-3-*.json runs/electrons/pbe-def2-svp-1/
done
.venv/bin/python scripts/contact_tables.py --pbe-shells 2 --extra pbe-def2-svp-2 pbe-def2-tzvp-1 --profiles
.venv/bin/python scripts/contact_view.py examples/contacts/forces.html
```

## How well do cheaper models reproduce these forces?

Use PBE-D3(BJ)/def2-SVP at grid 1 as a common computational reference. For each 57-atom fragment, keep its original 32 sites and omit the 25 artificial caps when scoring. The caps are present in every force calculation. The score over 128 sites below counts each fragment separately. The force error is the square root of the mean squared error over all 384 Cartesian components. The direction is the sign and axis of the largest absolute component. For the screened column also require 0.05 < |F| < 30 eV/Å and a second-largest component magnitude of at most 93% of the largest in PBE.

| Method | Component RMSE (eV/Å) | Correct direction | Correct after screening |
| --- | ---: | ---: | ---: |
| Zero | 1.206 | No direction | No direction |
| AIREBO | 1.034 | 53/128 | 53/119 |
| GFN2-xTB | 0.338 | 97/128 | 91/119 |
| AIMNet2, four-member mean | 0.542 | 87/128 | 84/119 |

At the two compressed H sites on this boundary the ensemble gave +7.77 and +7.72 eV/Å compared to +3.69 and +3.66 for PBE. On the smaller 30-atom boundary the ensemble gave +4.40 and +4.64. Its estimate can move appreciably as caps and nearby atoms change. The [AIMNet2 checkpoint](https://huggingface.co/isayevlab/aimnet2-wb97m-d3) targets a different electronic method, ωB97M-D3. This comparison uses the same public checkpoint as [the nanotube audit](../reports/md22-aimnet.json). Model spread describes variability between its four members.

Apply each member to the central geometry and at 12 specified offsets. Check the central force by rotating and translating the fragment, reversing the atom order and predicting the central geometry in a batch of one. Check centered finite differences at 0.002 Å. With this single-precision input, reject a difference exceeding 0.02 eV/Å. Use the shell, site and input hashes to compare on the original geometries. The score includes the ten shared nonzero displacements per 30- and 57-atom frame. The archive keeps all 48 member predictions, including the 115-atom geometries. For the integer-occupation PBE scores we omit the entire 115-atom shell because [two of its reference calculations failed](../reports/rejected-contacts.json). The default builder requires all three shells. `--pbe-shells 2` records the smaller comparison and every omitted case in the manifest. It still requires all 12 xTB and AIREBO geometries.

```sh
# Using the Spark environment with aimnet 0.2.6 and Torch 2.12.1
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python scripts/cluster_neural.py
# After writing all reference tables
python scripts/score_fragments.py
```

Add `--contacts artifacts/atompile/contacts --ensemble runs/electrons/aimnet.json` to the dataset command alongside the three parent motion studies. The independent score recomputes the projections, includes a zero baseline and keeps the fragment sizes separate.

## Test the placement model

After checkpoint selection, run `python scripts/measure_sites.py` in the CUDA environment with the placement adapter and the verified contact tables. Compare the pretrained and adapted models on all 32 native sites in each of four 57-atom fragments. This gives 512 questions covering four tasks. Use the same 1.65 Å threshold, H C N O menu and PBE-D3(BJ)/def2-SVP labels throughout. Keep all sites, even for small forces and near-tied labels. Also report the subset passing the angle, distance and force screens of the training questions. The `most_frequent` count describes label imbalance using the answers.

At H, its rim parent and the bushing carbon, score 24 orientations. The remaining original sites appear once. The two models each see 1,616 prompts. Compare identity, ensemble and rotation agreement separately. Save the full per-site results under `runs/diagnostics`. The two contacts come from the same machine. Repeated sites, preparations and rotations are correlated observations and cannot support a population-level accuracy claim.

### Measured transfer

The [512-question comparison](../reports/fragment-transfer.json) used 387,032 prompt tokens with the repeated orientations. The scores below use the original file orientation at each of the 128 sites. The frequency column counts the most common correct answer in these fragments. It describes the label imbalance and uses the test labels.

| Task | Most frequent | Pretrained | Placement adapter | Geometry control |
| --- | ---: | ---: | ---: | ---: |
| Angle between first two neighbors | 76 | 11 | 71 | 128 |
| Count within 1.65 Å | 62 | 0 | 34 | 128 |
| Masked species | 108 | 23 | 21 | 116 |
| Signed force component | 32 | 12 | 17 | — |

For the [geometry controls](../reports/site-controls.json), calculate angles and counts directly from the **rounded text** supplied to the model. A separate rule for saturated hydrocarbons predicts carbon given two or more neighbors within 1.65 Å, hydrogen otherwise. That rule uses knowledge of the chemistry of these fragments. The model predicted hydrogen 123 times and identified only three of the 108 carbon atoms. A high score on the broader [coordinate comparisons](training.md#paired-coordinate-results) did not transfer to these sites.

On the 119 eligible force examples, the selected model scored 15 correct. For the 12 contact atoms it scored two in the original orientation and four after averaging the 24 orientations. Just 25% of individual directions agreed with the averaged choice after mapping to the original axes. Probability on the legal answers before renormalization averaged 98.8% for these force questions. Output formatting and physical accuracy are different tests.

At all 128 native sites we also applied the predicted file-axis move and looked up the [independent energy calculation](#does-a-small-move-lower-the-energy). With a 0.005 Å displacement the selected model lowered the GFN2-xTB energy at 49 sites, versus 54 before training, 55.2 in expectation under uniform choices and 118 using the PBE force. Mean changes for the selected model were +0.81 meV at 0.005 Å and +13.15 meV at 0.025 Å. These predictions are unsuitable for autonomous structural relaxation.

### Replay the contact predictions

The [compressed archive](../examples/contacts/native.json.gz) keeps both models' distributions for each site. The following command checks the frame and question against the recording. It needs no model weights.

```sh
nanollm query examples/contacts/h15558-2-damped.xyz --center 28 --task force \
  --method 'PBE-D3(BJ)/def2-SVP' --rotations 24 --recorded examples/contacts/native.json.gz
```

This example is a failure. The averaged placement model picks +z, opposite the largest signed PBE component. The two moves along +z raised the independent energy by 12.97 and 67.98 meV. Omit `--rotations 24` for the original orientation. All 32 native centers support the four tasks in the original orientation. Averaging is available for the three centers named above. Supply `--cutoff 1.65` with `--task shell`.

After generating the predictions and step energies, run `python scripts/verify_sites.py --export examples/contacts/native.json.gz` to verify all 512 questions, including the force signs, coordinates, probabilities and energy lookups.

## Does a small move lower the energy?

Suppose a model picks a force direction. How far should the atom travel? At each of the 128 original sites, displace just that atom by 0.005 Å or 0.025 Å along each signed axis. Recompute the energy with GFN2-xTB, holding the other 56 sites fixed. Repeat in a [coordinate system attached to the neighbors](training.md#local-force-study). This gives [3,072 energy differences](../reports/step-energies.json). Include the caps in the electronic calculation but never move them. Use eV for the signed change, with negative values indicating an improvement.

On the smaller step at least one of six moves lowered energy at every site in both frames. On the larger step even the best local direction left 36 sites at equal or higher energy, and 42 sites in the file frame. A rule that chooses a direction must still check its proposed step length. The zero displacement costs nothing and always gives zero change.

| Method choosing a local direction | Sites improved at 0.005 Å | Mean change, meV | Sites improved at 0.025 Å | Mean change, meV |
| --- | ---: | ---: | ---: | ---: |
| Uniform mean over all six | 55 expected | +0.47 | 33 expected | +11.64 |
| GPT-OSS before adaptation | 36 | +3.80 | 16 | +31.12 |
| Placement adapter | 88 | −3.07 | 54 | −4.08 |
| Local supervision, selected | 83 | −1.88 | 49 | +1.65 |
| Local self-play | 85 | −2.47 | 52 | −1.11 |
| Away from nearest site | 85 | −2.64 | 52 | −1.88 |
| Fitted radial forces | 89 | −3.28 | 56 | −5.71 |
| AIREBO force | 98 | −2.91 | 61 | −4.12 |
| AIMNet2 mean force | 125 | −5.90 | 86 | −19.48 |
| PBE-D3(BJ) force | 121 | −5.69 | 77 | −17.82 |
| GFN2-xTB force | 128 | −6.00 | 90 | −19.78 |
| Best of all six measured energies | 128 | −6.00 | 92 | −20.19 |

Every row uses the same GFN2-xTB energies. The force from the same method has an advantage here. PBE and AIMNet2 predict different energy surfaces. Even a correct direction on its own surface can raise the energy in this table. Each panel consists of four closely related fragments of two contacts. A binomial error estimate treating the sites as independent would be misleading.

On these fragments, the [new adapters](training.md#did-learning-the-local-axes-help) lost ground to their parent. The selected policy improved 83 of 128 sites at the small step but raised the mean energy at the large step. The placement adapter improved 88 of 128 locally and only 53 of 128 when restricted to the original file axes at the small step. The [site-level recording](../examples/contacts/moves.json) lets you inspect the selected predictions. The [comparison](../reports/direction.json) includes the controls, both frames and the split by fragment.

Rebuild the electronic measurements with these commands. Complete the [model evaluation](training.md#local-force-study) to add the adapter rows.

```sh
.local/electrons/bin/python scripts/step_energies.py
.venv/bin/python scripts/step_questions.py
```

After installation, try one small displacement without any model. This creates `moved.xyz` and `step.json` under a fresh destination. Choice A points to the nearest atom, B points away from it. C, D and E, F indicate the two remaining signed axes. Replace `--choice B` with `--adapter artifacts/snapshots/v1/nanollm-force` to query the separate local policy on a compatible GPU. On arbitrary input structures the output is an unverified proposal.

```sh
nanollm step examples/contacts/h15558-2-damped.xyz artifacts/demo-step --center 28 --choice B
```

Replay the [selected model's](../reports/reader-force.json) answer on H15558, site 28 in the zero-based XYZ order. It chose A and moved toward the nearest carbon by 0.005 Å. The independent GFN2-xTB calculation lowered the energy of this fragment by 12.33 meV. This is one of the measurements in the table.

```sh
nanollm step examples/contacts/h15558-2-damped.xyz artifacts/chosen-step \
    --center 28 --recorded examples/contacts/moves.json
```

## Sensitivity to orbital occupations

For both H15558 fragments with 115 sites, second-order restricted PBE reached a stationary point but failed the positive-gap check. The checked gaps were −0.00078635 Hartree after opening and −0.00323268 Hartree after damping. Use `python scripts/rejected_contacts.py LOG1 LOG2` on the two separate solver logs to retain the iteration history, input hashes, control and rejection values without storing a force label. The failure applies to this computational boundary and electronic state. It does not establish the electronic structure of the complete bushing.

The other compressed contact, H15703, failed the same check at −0.00022522 Hartree. Only its opened counterpart had a positive gap, 0.00814 eV. Its projected force was −2.23931 eV/Å, within 0.01663 eV/Å of the 57-atom result. The [four outcomes](../reports/outer-contacts.json) show which stationary points passed the independent unshifted test. The release omits the whole 115-site integer panel to avoid evaluating an incomplete set. The positive gap alone does not establish a ground state.

Keep a separate log for each run. After the second-order control, the three failure logs and one successful force record account for the whole set. For the measured outcomes, run

```sh
python scripts/rejected_contacts.py "$opened_15558_log" "$damped_15558_log" "$damped_15703_log"
python scripts/outer_contacts.py "$opened_15558_log" "$damped_15558_log" "$damped_15703_log"
```

We added a separate [fractional occupation calculation](../scripts/thermal_electrons.py). The [PySCF smearing procedure](https://pyscf.org/_modules/pyscf/scf/smearing.html) uses Fermi–Dirac populations at fixed electron number with width k<sub>B</sub>T. Compare force with the slope of the [electronic free energy](https://vasp.at/wiki/Hellmann-Feynman_forces), adding the same D3(BJ) correction to the energy and its derivative. Keep atomic positions fixed. Electronic temperature controls occupations. No thermal dynamics of the nuclei occur here.

Check the implementation on the 30-site H15558 compressed geometry using a deliberately large electronic temperature of 3,000 K. This gives substantial fractional occupation on the two frontier orbitals, 1.66776 and 0.33190. The projected force was 3.03276 eV/Å. Differencing the free energy at ±0.002 Å gave 3.03274 eV/Å. Differencing the internal energy instead gave 3.79059 eV/Å. The difference matters at this temperature. Retain the 0.005 eV/Å acceptance threshold for the free energy test.

```sh
py=.local/electrons/bin/python
"$py" scripts/thermal_electrons.py
"$py" scripts/thermal_electrons.py --keys h15558-3-opened --differences
```

The larger diagnostic uses 300 K electronic occupations. Keep its results separate from the integer-occupation force panel. The solver checks electron count, the unshifted orbital gradient, re-evaluated occupations and free energy, and total force before reporting a gradient.

### Checking the electron density

The first 300 K iteration on the opened H15558 fragment stopped without convergence. The most recent saved density was at step 24. The orbital gradient norm at that step was still 0.0001017. An attempted change to mix matrices using density errors failed even on the smaller 3,000 K control after 80 steps. Neither attempt supplies an energy or a force label.

The [retry](../scripts/thermal_density.py) retains the standard PySCF iterations. It tightens the orbital threshold from 8 × 10⁻⁶ to 3 × 10⁻⁷ and adds a check on the density. After PySCF accepts an iteration, diagonalize the raw Fock matrix and refill the orbitals at fixed particle number. Let D′ be this new density, D the density of the iteration and L the lower Cholesky factor of the overlap matrix. Require the Frobenius norm of Lᵀ(D′ − D)L to be below 5 × 10⁻⁷. Recheck it after the final unassisted step at a tolerance of 10⁻⁴. The density check sees changes in diagonal occupations even when eigenvectors remain unchanged.

On the control, the stricter calculation gave 3.032768 eV/Å against a free energy slope of 3.032740 eV/Å. It differed from the original gradient by 0.000013 eV/Å. The [audit](../scripts/thermal_audit.py) checks each saved matrix, convergence history, thermodynamic identity and derivative. It requires all four 115-site fragments by default. To reproduce the two small controls alone, use

```sh
.local/electrons/bin/python scripts/thermal_electrons.py
.local/electrons/bin/python scripts/thermal_density.py h15558-1-damped
.venv/bin/python scripts/thermal_audit.py --keys --report artifacts/free-control.json
.venv/bin/python scripts/thermal_audit.py --density --keys --report artifacts/density-control.json
```

To retry a larger calculation, pass its key as the positional argument to `thermal_density.py`. For the opened H15558 case we used `--guess runs/thermal-electrons/h15558-3-opened-300K/base-latest.npy` after the initial failure. A saved guess can change the electronic solution. Its hash accompanies the result.

### Results for all four outer fragments

The [stationary audit](../reports/thermal-contacts.json) accepted all four 115-site geometries and their ±0.002 Å displacements. These use 300 K for the electrons with the nuclei held fixed. The [joint record](../reports/outer-contacts.json) retains the three rejected integer-occupation attempts alongside these results.

| H and preparation | Force, eV/Å | Negative free-energy slope | Negative internal-energy slope | Frontier occupations |
| --- | ---: | ---: | ---: | ---: |
| 15558, damped | +2.98150 | +2.98148 | +2.86907 | 1.432, 0.568 |
| 15558, opened | −2.24223 | −2.24221 | −2.24464 | 1.142, 0.858 |
| 15703, damped | +3.23710 | +3.23708 | +3.26615 | 1.330, 0.670 |
| 15703, opened | −2.25611 | −2.25609 | −2.25351 | 1.172, 0.828 |

Here a positive projection points away from the nearest bushing carbon. Comparing the analytic force with the free-energy slope gives a maximum discrepancy of 0.000027 eV/Å. Using internal energy instead would shift the damped H15558 result by 0.1124 eV/Å. The electron entropy term matters for this geometry.

Relative to the original 57-site values, the two damped forces differ by −0.7070 and −0.4194 eV/Å while each opened projection changes by less than 0.0007 eV/Å. This first comparison changes both orbital occupations and the fragment boundary. It measures sensitivity to the combined choices. The largest shell still contains artificial terminations and a restricted electronic state.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.local/electrons/bin/python
"$py" scripts/thermal_density.py h15558-3-opened \
    --guess runs/thermal-electrons/h15558-3-opened-300K/base-latest.npy
for key in h15558-3-damped h15703-3-opened h15703-3-damped
do
    "$py" scripts/thermal_density.py "$key"
done
.venv/bin/python scripts/thermal_audit.py --density
.venv/bin/python scripts/outer_contacts.py "$opened_15558_log" "$damped_15558_log" \
    "$damped_15703_log" --thermal runs/thermal-stationary
```

### Hold the electronic conditions fixed

Use the same 300 K occupation protocol for all three boundaries. [The driver](../scripts/thermal_size.py) verifies the outer calculation and adopts the same solver, grid, orbital basis and convergence requirements. It repeats the force and two displaced electronic calculations for each of eight smaller fragments. The separate 3,000 K check is a control.

```sh
"$py" scripts/thermal_size.py --prepare
"$py" scripts/thermal_size.py
.venv/bin/python scripts/thermal_boundary.py --partial
.venv/bin/python scripts/thermal_boundary.py
.venv/bin/python scripts/thermal_boundary.py --verify
.venv/bin/python scripts/thermal_boundary.py --portable
```

Use `--partial` to audit completed cases during collection. Full verification also checks density matrices and solver hashes. The portable check reproduces numeric results from the published geometry, force and convergence records. It does not require PySCF or the full matrices.

The [matched results](../reports/thermal-size.json) recover the same change with boundary size, even at the same electronic temperature. Values below are projected forces in eV/Å. The two preparations come from the same 15,824-atom machine. The sign indicates direction along each specified probe axis.

| Site and geometry | 30 atoms | 57 atoms | 115 atoms | 115 minus 57 |
| --- | ---: | ---: | ---: | ---: |
| H15558, damped | 3.66273 | 3.68830 | 2.98150 | −0.70680 |
| H15558, opened | −2.14420 | −2.24292 | −2.24223 | +0.00069 |
| H15703, damped | 3.35118 | 3.65631 | 3.23710 | −0.41920 |
| H15703, opened | −2.18450 | −2.25592 | −2.25611 | −0.00019 |

Changing from integer to 300 K occupations on the 30- and 57-atom fragments changed the force by at most 0.000192 eV/Å. The change on extending the damped fragments is much larger, and the gap between frontier levels narrows below 0.05 eV on the largest shell. The 3,000 K control on the 30-atom H15558 damped case shifted the force by −0.630 eV/Å relative to 300 K. None of these calculations heats the nuclei.

AtomPile’s `interface_fermi` stores 13 rows linked to the 39 electronic states. For every row the analytic projection agreed with the central difference of the free energy to within 0.000029 eV/Å. Derivative consistency does not establish convergence with shell size. In particular the damped 57-atom values are poor approximations to the 115-atom ones.

### Producing an independent starting point

[The potential mixer](../scripts/thermal_guess.py) takes a trial Kohn–Sham matrix, solves for a density with Fermi occupations, and rebuilds the matrix from that density. It minimizes a linear combination of the last 14 matrix residuals with coefficients summing to one, then takes 45% of the predicted correction. Both the matrix difference and the orthonormal density change must be below 2 × 10⁻¹⁰ in Frobenius norm. Its only output for the calculation is an initial density. A second run of the density-checked solver still has to pass all the same tests, including the two displaced calculations.

On H15558 with 30 atoms, 23 mixer steps gave residuals of 5.76 × 10⁻¹¹ and 1.05 × 10⁻¹⁰. Starting there changed the projected force by 1.3 × 10⁻⁸ eV/Å. The free-energy derivative still agreed within 0.000029 eV/Å. This tests the solver on a small fragment. It cannot establish convergence for the larger shell.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.local/electrons/bin/python
"$py" scripts/thermal_guess.py h15558-1-damped runs/potential-starts/control.npy
"$py" scripts/thermal_density.py h15558-1-damped \
    --guess runs/potential-starts/control.npy --dest runs/thermal-preconditioned
.venv/bin/python scripts/thermal_audit.py --folder runs/thermal-preconditioned \
    --density --keys --report artifacts/potential-control.json
```

### Do the two solvers find the same density?

[The comparison](../reports/density-comparison.json) uses the unshifted geometries. It checks the Fermi occupations and particle count and measures the Frobenius distance between spin-summed density matrices after conversion to the same orthonormal basis. It also compares the sorted eigenvalues of those matrices. The reference density is the one used by the gradient calculation.

| Site | Atoms | Electronic temperature | Mixer steps | Density distance | Relative distance | Largest occupation change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H15558, damped | 30 | 3,000 K | 23 | 1.07 × 10⁻⁷ | 7.97 × 10⁻⁹ | 4.18 × 10⁻⁹ |
| H15558, opened | 115 | 300 K | 26 | 3.12 × 10⁻⁷ | 1.07 × 10⁻⁸ | 1.59 × 10⁻⁷ |
| H15558, damped | 115 | 300 K | 33 | 4.59 × 10⁻⁷ | 1.57 × 10⁻⁸ | 1.70 × 10⁻⁷ |
| H15703, damped | 115 | 300 K | 29 | 4.71 × 10⁻⁷ | 1.61 × 10⁻⁸ | 1.32 × 10⁻⁷ |
| H15703, opened | 115 | 300 K | 34 | 3.05 × 10⁻⁷ | 1.04 × 10⁻⁸ | 3.23 × 10⁻⁸ |

For H15558 the potential mixer started from densities saved at iterations 18 and 39, respectively. It used iteration 38 for the damped H15703 contact and the converged reference for the opened one. The latter tests whether further mixing changes the reported state. All four relative distances are below 1.7 × 10⁻⁸, despite changing how the self-consistent field is solved. The two calculations share their early histories and can both miss another electronic state. The separate [finite-difference checks](#results-for-all-four-outer-fragments) also require displaced geometries.

The comparison script reads the converged references from `runs/thermal-stationary`. Each second solution needs both its NumPy array and its matching convergence record.

```sh
p=runs/potential-starts
"$py" scripts/thermal_guess.py h15558-3-opened "$p/opened18.npy" --guess "$p/h15558-3-opened-step18.npy"
"$py" scripts/thermal_guess.py h15558-3-damped "$p/damped39.npy" --guess "$p/h15558-3-damped-step39.npy"
"$py" scripts/thermal_guess.py h15703-3-damped "$p/h15703d.npy" --guess "$p/h15703-3-damped-step38.npy"
"$py" scripts/thermal_guess.py h15703-3-opened "$p/h15703o.npy" \
  --guess runs/thermal-stationary/h15703-3-opened-300K/base-density.npy
"$py" scripts/thermal_compare.py "$p/control.npy" "$p/opened18.npy" "$p/damped39.npy" \
  "$p/h15703d.npy" "$p/h15703o.npy"
```

## Does the disagreement persist during motion?

The [stored flexible trajectories](motion.md#replay-diagnostics-and-data) contain the same two local rim and bushing environments in all 14 topology records. Coordinates, temperatures, cut patterns and input speeds vary. Keep their existing `diagnostic` designation. The two sites and the thermal seeds are related. These measurements cannot establish a performance gain on other machines.

The [protocol](../configs/moving-contacts.json) uses all 2,504 frames, including repeated starts and the transition out of the bath. Recover each hydrogen, its original parent and its bushing carbon through the follower’s source numbering. Check every bond cut and add the 25 boundary hydrogens to the 32 native sites exactly as in the static 57-atom calculation. Record any boundary failures. Do not reposition the other atoms.

For each contact, compare staying still with moving the hydrogen 0.01 Å away from or toward the named bushing carbon. Compare AIREBO and GFN2-xTB on identical coordinates. The primary quantity is the extra GFN2-xTB energy of the move selected by AIREBO above the best of these three moves under GFN2-xTB. Average over the two sampled hydrogens on each driven frame strictly after rotation starts, for the two warm plans. Also count disagreements, separate preparations and repeat the summary with repeated coordinates counted once. Electronic calculations use neutral singlets. These three energy measurements give a local check on a single step.

Fix eight checks with PBE-D3(BJ)/def2-SVP before running the comparisons. Take the two contacts in the uncut `search` and `opened` assemblies at 3 ps of driven motion for both thermal seeds. Compute all three energies and the analytic force at the starting point. Keep failed attempts. Inspect discrepancies between the central derivative at ±0.00001 Å and the projected force for the cheaper methods at the midpoint of every driven trajectory.

### Sensitivity check after a convergence failure

At geometry 4706 the first PBE calculation for moving toward the bushing failed its convergence check. The other two points alone cannot identify the minimum of three. Keep this result as a failure in the diagnostic data. The following [secondary comparison](../configs/moving-occupations.json) was designed after observing the failure and the small gap at the starting position.

Repeat **all eight** midpoint cases at zero displacement and ±0.01 Å with the [stricter integer solver](../scripts/cluster_retry.py). Check the unshifted orbital residual and require a positive gap. Separately use the [density convergence test](#checking-the-electron-density) and Fermi occupations at 300 K. Compare the free energies, including the same dispersion correction. For the latter calculation, compare the projected analytic force with the free energy slope at ±0.002 Å. Require agreement within 0.005 eV/Å. Record a failed point for any missing result and compare directions only for complete triples. The electronic temperature changes orbital populations while the nuclear positions remain fixed.

### What changed as the gears turned?

[Follow one contact through the drive](../examples/contacts/moving.html). The dashed line points along the tested displacement. Each time point in the chart measures how much excess energy a single choice would cost on the same fragment under GFN2-xTB. The fragment returns to its recorded state for the next comparison. These moves do not change the saved trajectory.

**AIREBO and GFN2-xTB selected the same step on 1,222 of 3,360 warm, driven observations** after startup. Taking the step favored by AIREBO left an average of **18.00 meV** above the best choice under GFN2-xTB. The gap reached 60.09 meV. In 1,219 cases that step lowered the GFN2-xTB energy, in 1,109 it raised it, and in 1,032 AIREBO chose no displacement. All 3,360 primary geometries were distinct. Giving each of the [28 trajectories](../reports/moving-trajectories.csv) equal weight gives the same 18.00 meV excess.

| Stage or subset | Observations | Toward under xTB | Away | Stay | Same step under AIREBO | Mean excess in meV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Warm, driven, after start** | **3,360** | **3,298** | **55** | **7** | **1,222** | **18.00** |
| ↳ Within 1.65 Å of bushing | 960 | 898 | 55 | 7 | 330 | 4.04 |
| ↳ Farther than 1.65 Å | 2,400 | 2,400 | 0 | 0 | 892 | 23.58 |
| Unheated, driven, after start | 960 | 0 | 960 | 0 | 0 | 27.58 |
| Driven start | 72 | 56 | 16 | 0 | 30 | 16.79 |
| Heating, including start | 616 | 564 | 52 | 0 | 232 | 17.91 |
| All saved observations | 5,008 | 3,918 | 1,083 | 7 | 1,484 | 19.81 |

The two indented subsets partition the first row. Only the manual and search runs were within 1.65 Å on the primary subset. Preparation and structure vary at the same time. [Always moving toward the bushing](hydrogen.md#transfer-to-a-moving-gear) already matches 3,298 primary labels, yet misses every unheated one. The primary measure compares energy differences within a single model. It does not tell us which model is more accurate.

Do the 25 boundary hydrogens account for the difference? On the primary subset the projected AIREBO force on the fragment had the same sign as the full machine's AIREBO force at 3,345 of 3,360 sites. The mean length of the force-vector difference was 0.01691 eV/Å. AIREBO and GFN2-xTB agreed in sign at only 1,787 sites on identical capped fragments. This check addresses the boundary change under AIREBO. Electronic forces could be more sensitive to the fragment size or termination.

Two numerical checks address the calculations themselves. The [independent AIREBO runs](../reports/moving-replication.json) agreed on every action. Across 14,868 energies and 839,268 force vectors their largest absolute differences were 2.21 × 10⁻¹⁰ eV or less and 3.08 × 10⁻¹⁰ eV/Å or less per component. Separately, 72 midpoint checks gave maximum discrepancies between projected forces and central energy differences of 1.60 × 10⁻⁵ eV/Å for AIREBO and 2.45 × 10⁻⁵ eV/Å for GFN2-xTB. Neither check tests transfer to another machine.

### What did the independent PBE checks show?

At 3 ps GFN2-xTB favored moving toward the bushing in all eight checks. **PBE agreed in the four opened cases and reversed that direction in both complete compressed cases.** The two other compressed cases remain unresolved. The [complete results](../reports/moving-contacts.json) retain all eight cases. Energy changes in this table are PBE-D3(BJ)/def2-SVP relative to staying, in meV. Links open the corresponding instant in the trajectory.

| Geometry | Preparation | H | Gap, Å | AIREBO choice | PBE away | PBE toward | PBE choice |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| [2534](../examples/contacts/moving.html#2586-6) | Opened A | 15558 | 2.221 | Away | +20.60 | −19.65 | Toward |
| [2535](../examples/contacts/moving.html#2587-6) | Opened A | 15703 | 2.153 | Away | +25.64 | −24.66 | Toward |
| [2674](../examples/contacts/moving.html#2730-6) | Opened B | 15558 | 2.195 | Away | +18.83 | −17.93 | Toward |
| [2675](../examples/contacts/moving.html#2731-6) | Opened B | 15703 | 2.128 | Stay | +23.66 | −22.71 | Toward |
| [4706](../examples/contacts/moving.html#4802-6) | Search A | 15558 | 1.281 | Away | −2.55 | Failed | Incomplete |
| [4707](../examples/contacts/moving.html#4803-6) | Search A | 15703 | 1.291 | Stay | −1.90 | +3.07 | Away |
| [4846](../examples/contacts/moving.html#4946-6) | Search B | 15558 | 1.276 | Toward | Failed | Failed | Incomplete |
| [4847](../examples/contacts/moving.html#4947-6) | Search B | 15703 | 1.280 | Toward | −0.68 | +1.81 | Away |

At 4846 the starting state failed as well. There are 20 converged points out of 24 attempts and only six complete decisions. AIREBO matched none of the six PBE choices. Its mean excess on the PBE surface was 25.73 meV. GFN2-xTB matched four of six and cost 1.24 meV on average. The [Carbon fits](hydrogen.md#transfer-to-a-moving-gear) both chose toward at all eight. Both complete compressed checks concern H15703, while both incomplete ones concern H15558. With such closely related geometries, partial convergence and different electronic approximations, these numbers cannot establish general accuracy.

### Do fractional occupations change the direction?

The [occupation check](../reports/moving-occupations.json) repeats those same eight fragments. The stricter integer solver accepted 18 of 24 energies. All three positions at 4706 and all three at 4846 failed. The six complete decisions agreed with the original calculation. Their largest energy-difference change was below 0.00008 meV. A lower failure count in the original calculation does not guarantee smaller errors in every case.

With Fermi occupations at 300 K all 40 points passed. The steepest discrepancy between the calculated force and the central free energy slope was 0.000024 eV/Å or less. The six cases having complete results under both treatments agreed on the best move. Their largest difference in estimated cost for a displacement was 0.061 meV or less.

| Geometry | Away, meV | Toward, meV | Projected force, eV/Å | Lowest free energy |
| ---: | ---: | ---: | ---: | --- |
| 2534 | +20.599 | −19.650 | −2.013 | Toward |
| 2535 | +25.637 | −24.657 | −2.515 | Toward |
| 2674 | +18.827 | −17.932 | −1.838 | Toward |
| 2675 | +23.655 | −22.706 | −2.318 | Toward |
| 4706 | −2.942 | +3.972 | +0.345 | Away |
| 4707 | −1.904 | +3.073 | +0.248 | Away |
| 4846 | −0.657 | +1.667 | +0.116 | Away |
| 4847 | −0.738 | +1.854 | +0.129 | Away |

Each energy is relative to leaving H in place. AIREBO picked the best of the three positions on one of eight and its mean cost above the minimum was **19.60 meV**. GFN2-xTB and both Carbon fits always picked toward. This agreed on the four opened contacts, missed all four compressed ones and cost **2.10 meV** on average. Extra agreement on the opened contacts cannot establish that these models distinguish the two directions. The test concerns capped fragments with all other coordinates held still. It cannot determine which drive runs in a laboratory.

These are post hoc diagnostics. Preserve the original failures in the moving contact supplement. The two results for H15558 on the compressed contacts use the second electronic model and its free energy objective. No tested gear or learned policy was chosen using these extra results.

For a local check of the reported slopes and choices run `pytest -q tests/test_moving_occupations.py`. To repeat the calculation first reconstruct `runs/moving-contacts/inputs` as below and use the pinned solver environment. Add `--verify` to the first two commands to check a completed run without computing new points.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.local/electrons/bin/python scripts/moving_occupations.py integer
.local/electrons/bin/python scripts/moving_occupations.py fermi
python scripts/occupation_results.py --out runs/my-occupations.json
```

### Check the supplement

[Read one contact](data.md#read-a-moving-contact) with just the research dataset. The [independent audit](../reports/moving-audit.json) recovers every position from v1, verifies the measurements, rebuilds all answers and counts. Solvers are unnecessary to check a saved comparison.

```sh
folder=artifacts/experiments/moving-contacts
pin=6dc046f429a8c367c2739d0a28b738e8b02438cd74c7d55962655bd658e5f7de
work=runs/inspect-moving
mkdir -p "$work"
python scripts/check_moving.py "$folder" --sha256 "$pin" \
  --parent artifacts/snapshots/v1/atompile --out "$work/audit.json"
python scripts/hydrogen_motion.py --folder "$folder" --out "$work"
python scripts/moving_view.py "$folder" --sha256 "$pin" \
  --hydrogen "$work/hydrogen-motion.json" --out "$work/moving.html"
```

The final command also works without `--hydrogen` for a comparison of AIREBO, GFN2-xTB and the PBE checkpoints alone. The [flat table](../reports/hydrogen-motion.csv.gz) includes the reference choices and the predictions. The independent audit and predictions were byte-identical across the two hosts.

To repeat the measurements use an empty work area, the pinned AIREBO setup and the [electronic solver environment](#reproduce). The input hash below identifies both coordinates and provenance. Use one thread per solver process. Each measurement file records successes or failures. The command can resume with the same setup. `--verify` reads existing receipts and rejects missing points.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=runs/moving-contacts
hash=0792707377db8bd71e191232e97b529d1d340efdd9cf01e1f1f12db1b873079e
python scripts/moving_inputs.py artifacts/snapshots/v1/atompile --out "$root/inputs"
python scripts/moving_measure.py airebo --sha256 "$hash"
.local/electrons/bin/python scripts/moving_measure.py xtb --sha256 "$hash"
.local/electrons/bin/python scripts/moving_measure.py pbe --sha256 "$hash"
for m in airebo xtb pbe
do
  python scripts/moving_table.py condense "$m" --sha256 "$hash" --out "$root/packed/$m"
done
```

Use `python scripts/moving_table.py compare` on the two independent AIREBO folders. The package build requires the first folder to match `reports/moving-replication.json`. For a new pair of builds generate that report in a separate checkout with the new solver identities. The following commands assume the two measured folders are in place and the chosen output directories are new.

```sh
python scripts/moving_table.py compare "$root/packed/airebo" "$root/other/airebo" \
  --out reports/moving-replication.json
python scripts/moving_package.py --sha256 "$hash" --out artifacts/experiments/moving-contacts \
  --reports reports
```
