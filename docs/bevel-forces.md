# Do two force models agree on the right-angle gears?

The [relaxation study](bevel-flex.md) placed the pilot and the selected build at the same angles. At fixed supports, a large difference in tooth forces nearly vanished as the atoms moved. AIREBO both chose the final coordinates and supplied those forces. Here a second model evaluates the **same coordinates**. All 10,092 atoms remain present.

**This is an extrapolation test.** The [AIMNet2 authors](https://github.com/isayevlab/aimnetcentral/blob/main/docs/models/aimnet2.md#limitations) describe validation up to about 100 heavy atoms in molecules. This machine contains 6,640 carbon atoms and 3,452 hydrogens. Large disagreement is reason to question a prediction. A small spread would still leave possible errors shared by all four models. No electronic calculation of the whole assembly is available here.

## What is fixed?

- Use the [public force and position tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-flex) with their [pinned manifest](../reports/bevel-flex-dataset.json). Preserve the test split. This second comparison was specified after the AIREBO analysis.
- Use the pilot 1280 and selection 1858 on the same 32 installations. For each rotation direction take the two angles at the pilot's maximum mesh reaction, then the two at the selection's maximum reaction. Reuse both builds at every angle pair. The two cases with reactive overlap on the selected build have no eligible comparison there.
- For each eligible pose evaluate the initial geometry and the AIREBO minimum with the original tube anchors held. This gives **508 structures**, 254 in each condition. Use all four [AIMNet2 ωB97M-D3 members](https://huggingface.co/isayevlab/aimnet2-wb97m-d3/tree/9f251a1400101048e2a71f4d28e3c5116bde18eb). Give each one finite, neutral assembly in the original drawing order and world coordinates. Keep all sites, including the supports, when computing forces.
- Use float32 inputs and the calculator's [damped shifted force method](https://isayevlab.github.io/aimnetcentral/long_range/#dsf-damped-shifted-force) at 15 Å with damping 0.2. The D3 cutoff is also 15 Å. Record all four energies, partial charges and Cartesian force fields. Each method has its own energy reference. Only forces and within-model energy differences enter the checks.

## What do we measure?

Sum every force on the **output gear and its tube**. Forces internal to that side cancel. The sum includes any interaction with the opposite gear or tube. For the neural model take the vector average of the four predictions before measuring the length in nN. Averaging four lengths would conceal opposed forces.

For each installation subtract the pilot magnitude from the selected magnitude after AIREBO relaxation. Average the four paired differences, two signs times two peak sources. Average across the 30 complete installations. Report each member separately and compare to the AIREBO result on those exact poses. Draw whole installations with replacement 8,192 times for the 5th and 95th percentiles. Repeat before relaxation. Also compare each mounting at its own peak, retaining the two installations where one cross-comparison failed. [Read the comparison plan](../configs/bevel-forces.json).

Track the direction and magnitude of disagreements, including forces on the 9,110 unconstrained sites. An AIREBO minimum can have a substantial slope in a second energy model. Static comparisons do not measure energy delivery, damage or stability over time.

## Does the force difference survive a change of model?

**The models disagree on both direction and magnitude.** For 246 of the 254 AIREBO minima the output-side force vectors from AIREBO and the four-member mean make an obtuse angle. The median cosine is −0.447. Before relaxation, none of the 254 mean predictions pointed more than 90° away from AIREBO. All 508 states passed the numerical balance check. Balanced forces can still disagree about which way the gears push one another.

The [primary comparison](../reports/bevel-forces.json) uses the 30 complete installations after relaxation, averaging four angle pairs per installation. Smaller magnitudes on the selected build give a negative difference. Entries are in nN. The intervals resample the installations and condition on the particular force predictor.

| Predictor | Pilot | Selected | Selected − pilot | 5th to 95th percentile | Installations with a decrease |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIREBO | 0.446 | 0.442 | −0.004 | −0.012 to +0.005 | 21 |
| Mean neural vector | 3.836 | 3.477 | −0.359 | −0.421 to −0.296 | 29 |
| Member 0 | 3.325 | 5.364 | +2.040 | +1.922 to +2.173 | 0 |
| Member 1 | 1.420 | 1.093 | −0.327 | −0.390 to −0.263 | 27 |
| Member 2 | 16.568 | 16.910 | +0.342 | +0.078 to +0.605 | 10 |
| Member 3 | 1.431 | 1.594 | +0.163 | +0.136 to +0.189 | 0 |

Three members predict an increase on average. Taking the length of the mean vector gives a decrease because different directions can cancel. In every relaxed structure at least one pair of neural predictions points more than 90° apart. Omitting member 0 gives **+0.107 nN**. Omitting 2 gives **+0.381 nN**. Omitting 1 or 3 gives −0.420 or −0.538 nN. The installation interval does not capture this model uncertainty.

Member 2 assigns an absolute charge above one elementary charge to a median of 158 sites per relaxed assembly. The median largest absolute charge is 3.085 e, versus 0.161–0.459 e for the other three. The free-site root mean square force at the minima has a median of 0.0000494 eV/Å with AIREBO and 3.87 eV/Å with the mean neural vector field. The original optimizer minimized AIREBO. These are two slopes at one set of coordinates, without reoptimization.

On the **unrelaxed** matched angles, the AIREBO difference was +2.508 nN and the mean neural difference was −0.349 nN. Using each design at its own peak instead changes the comparison. For the 32 own-peak installations after relaxation, AIREBO gives +0.011 nN and the neural ensemble gives −0.549 nN. Cases 9 and 20 lacked the selected build at the pilot's forward peak in the matched panel. They remain in the own-peak panel.

Use the separate member fields to test model sensitivity. The apparent reduction in the mean neural reaction is too sensitive to the choice of members to establish a more reliable machine.

## How does the complete assembly fit in memory?

A dense array of neighbor features is large even when the physical radius is short. The [CPU implementation](../src/nanollm/neural_contract.py) accumulates directly into each atom's environment, then propagates the derivatives back to both the shared features and geometric basis. The rest of the model, charge constraint, dispersion and force calculation run in the original library. Only first derivatives of a single finite system are supported.

The [checks](../src/nanollm/bevel/force_cpu.py) use one cold example excluded from the warm comparison. Compare to the unmodified calculator on its first 252, 504 and 1,300 sites. The last crop has severed bonds and serves only to check arithmetic. On the full structure reverse the atom order, cycle all axes and translate the system. Undo those operations to compare forces. Check total force balance and translate the whole output side by ±1/32 Å along the world y axis. Compare the derivative of the energy with the predicted force and vary the electrostatic damping on the original state.

## Reproduce the force measurements

Use a checkout and follow the [download guide](../RELEASE.md#download-the-follow-up-experiments) for `bevel-flex`. Use a separate CPU environment for the optional calculator. The training environment has its own Torch version. Run the measurement in a directory with room for about 330 MB of predictions plus temporary files. The first call verifies the public checkpoint against [five file hashes](../src/nanollm/neural.py).

```sh
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv venv --python 3.12 .validator
uv pip install --python .validator/bin/python 'aimnet==0.2.6' 'torch==2.12.1' 'nvalchemi-toolkit-ops==0.6.0' 'warp-lang==1.20.1' 'numpy==2.4.6' 'scipy' 'pyarrow' 'httpx'
py=.validator/bin/python
mkdir -p runs/bevel-forces
check=runs/bevel-forces/check.json
"$py" scripts/bevel_forces.py calibrate --check "$check"
"$py" scripts/bevel_forces.py measure --check "$check" --limit 1
"$py" scripts/bevel_forces.py measure --check "$check"
"$py" scripts/bevel_forces.py verify --check "$check"
```

A restart reads and verifies completed states. The final command checks identities, coverage and the hashes of array values without calling the model again. Keep a new calibration and its measurements together when repeating the calculation.

## Which checks failed on the first attempt?

The [first calibration](../reports/bevel-force-checks.json) failed two of seven checks on the cold assembly. Per-atom forces agreed with the stock calculation to 0.000170 eV/Å on the three small inputs. Rotating, translating and reversing the order of all 10,092 atoms changed the output force by at most 0.000354 nN, but shifted the total energy by up to 0.02316 eV against a limit of 0.020 eV. The largest disagreement with a central energy slope was 0.15981 eV/Å against a limit of 0.080. Member 2 gave a y force of −7.533 eV/Å compared with −7.373 eV/Å from the energy change. The measurement script refuses this calibration. No warm measurements were run with it.

On that one diagnosis, changing the damping from 0.20 to 0.15 changed a member's predicted output force by 16.70 nN. Different members even predicted opposite directions. Check numerical precision and the physical sensitivity separately before interpreting a force.

## What changed on the repeat?

Two charge corrections in the calculator sum contributions over the full system. The [revised runner](../src/nanollm/neural_contract.py) passes double-precision values through those updates, including their derivatives. It returns the charges and features to float32 before the next learned layer. The learned weights, atom order, force method and [seven acceptance limits](../configs/bevel-forces.json) stayed fixed.

| Largest error | First evaluation | Higher precision | Limit |
| --- | ---: | ---: | ---: |
| Energy vs stock, eV | 0.000443 | 0.000121 | 0.002 |
| Force vs stock, eV/Å | 0.000170 | 0.000223 | 0.002 |
| Energy under transformation, eV | 0.02316 | 0.00458 | 0.020 |
| Site force under transformation, eV/Å | 0.00302 | 0.00244 | 0.010 |
| Output force under transformation, nN | 0.000353 | 0.000359 | 0.010 |
| System imbalance, nN | 0.000537 | 0.000503 | 0.003 |
| Slope vs force, eV/Å | 0.15981 | 0.01412 | 0.080 |

The [second check](../reports/bevel-force-precision.json) passed on the same diagnostic structure. This answers the numerical question for that control. The members still disagree strongly. In particular, the precision change did little to their four widely separated predictions for the net force on the output side.

## Which pieces can be checked with electrons?

Use the same **cold** assembly as in the arithmetic checks. We selected two places after inspecting a force model's response there. Neither site is an independent sample of gears. The [plan](../configs/bevel-patches.json) fixes their directions and boundaries.

- **At the teeth**, the closest two gear sites are hydrogens 2184 and 6143, 2.1731 Å apart. Start at their parent carbons 2172 and 6131. Translate the output piece as a rigid unit along the line from 2184 to 6143, including its added hydrogens. Positive force favors opening. Successive pieces include additional contacts.
- **Inside the output gear**, model member 0 predicted a particularly large force at unconstrained carbon 9511. It has four carbon neighbors. Move that site alone away from its nearest neighbor 9663. Positive force favors extending this bond. Also measure the size of the entire force vector on the site.

Grow a prescribed number of carbon bond shells around the seeds. Include any remaining carbon adjacent to more than one retained carbon and repeat until none qualify. Keep attached hydrogens. Replace each severed bond with one H atom 1.095 Å from the retained carbon along the original bond. Check the valences, charge parity and cap distances. Use the coordinates directly. No method gets to relax them.

| Bond shells | Atoms at the teeth | Atoms in the interior | Calculations |
| ---: | ---: | ---: | --- |
| 1 | 25 | 17 | Four methods |
| 2 | 62 | 64 | Four methods plus a larger orbital basis and a finer grid |
| 3 | 108 | 117 | Largest common boundary |
| 4 | 193 | 225 | AIREBO, GFN2-xTB, AIMNet2 |
| 5 | 264 | 319 | AIREBO, GFN2-xTB, AIMNet2 |
| 6 | 376 | 474 | AIREBO, GFN2-xTB, AIMNet2 |

Use the [same PBE-D3(BJ) and GFN2-xTB implementations](../scripts/cluster_energy.py) as for the [bushing comparison](contacts.md#measuring-forces). For PBE use neutral closed-shell fragments, def2-SVP, a density fit with def2-universal-jfit and PySCF grid level 1. At two shells repeat once with def2-TZVP and separately with grid level 2. Require a positive orbital gap at all three evaluations. For AIMNet2 compare the calculator's all-pairs electrostatics to the 15 Å damped treatment. The small systems allow both. The choice of neighbor list can also affect D3 coordination numbers.

At each boundary compute the force along the indicated displacement. Check it against minus the central energy slope at ±0.002 Å. A fragment with a different number of atoms has a different energy reference. Even a well resolved sign is specific to the given termination and displacement.

### Reproduce the boundary check

Start with the original force data and [shared LAMMPS build](bevel-flex.md#reproduce-the-comparison). Use the [electronic environment](contacts.md#reproduce) and the separate CPU environment above. The following commands can run on separate machines after copying `runs/bevel-patches/inputs`. Use identical source files and keep all outputs for inspection.

```sh
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
script=scripts/bevel_patches.py
.venv/bin/python "$script" prepare
.venv/bin/python "$script" airebo
.local/electrons/bin/python "$script" xtb
.local/electrons/bin/python "$script" pbe
.local/electrons/bin/python "$script" pbe --grid 2
.local/electrons/bin/python "$script" pbe --basis def2-tzvp
.validator/bin/python "$script" aimnet
.validator/bin/python "$script" aimnet-dsf
```

### Checks added after the first fragment results

The 25-atom and 62-atom teeth gave opposite force signs with PBE-D3(BJ). Two numerical derivatives at other boundaries missed their limits. These observations motivated [separate checks](../scripts/bevel_patch_checks.py). They do not alter the original calculations, membership of the panel or the derivative criteria.

**Orbital basis sharing.** A nearby molecule can lower a calculated electronic energy simply by supplying more basis functions. Use the [Boys–Bernardi counterpoise correction](https://orca-manual.mpi-muelheim.mpg.de/contents/essentialelements/counterpoise.html). For each ±0.002 Å tooth displacement calculate each fragment alone, with the missing nuclei replaced by [ghost centers](https://pyscf.org/user/gto.html) carrying the original orbitals. Keep the complete fitting basis and [the same numerical grid as the dimer](https://www.diracprogram.org/doc/release-19/tutorials/dft/bsse.html). Check identical counts, neutrality and positive gaps. Subtract the two electronic energy slopes, expressed as forces, from the total dimer force obtained from its energies. The isolated fragments move rigidly so their separate dispersion terms are constant. The full dimer retains D3(BJ). This estimates the effect of basis sharing for this method and geometry.

**Derivative failures.** Repeat the GFN2-xTB calculation for the six-shell tooth contact at accuracy 0.1 and 0.01. Repeat the all-pairs neural calculation on the five-shell interior. Compare analytic forces with slopes at ±0.001, ±0.002, ±0.004 and ±0.008 Å. Keep the original failures visible. If one member fails at the prescribed step, withhold a directional conclusion from the four-member average at that boundary.

**Assembly sensitivity.** Keep all four members for the primary result. Report each single member and four additional ensemble estimates leaving one out in turn. Summarize net charge and the largest absolute site charge, the largest and RMS free-site forces, opposing resultant directions and total force imbalance. These are sensitivity checks prompted by the calibration control. A large spread makes the ensemble an unreliable judge of that response.

Run the supplemental calculations once the inputs exist. The two analyses below require the original data, the completed measurements and the source checkout.

```sh
extra=scripts/bevel_patch_checks.py
.local/electrons/bin/python "$extra" tooth-1 xtb
.local/electrons/bin/python "$extra" tooth-2 grid tooth-3 basis
.validator/bin/python "$extra" aimnet
.venv/bin/python scripts/bevel_patch_results.py
.venv/bin/python scripts/bevel_patch_results.py --verify
.venv/bin/python scripts/bevel_force_results.py
.venv/bin/python scripts/bevel_force_results.py --verify
```

[Fragment analysis](../scripts/bevel_patch_results.py) verifies the terminations against the public state, then recalculates each derivative from stored force and energy arrays. [Full assembly analysis](../scripts/bevel_force_results.py) also compares all AIREBO paired differences to their values in the original relaxation report. Neither verifier requires the optional electronic or neural calculator.

## Does a larger fragment settle the force direction?

No. The sign of the force on the contact depends on how much surrounding material we include. The signed PBE force points toward opening at 25 atoms and toward closing at 108 atoms. Correcting for shared basis functions preserves both signs. The only intermediate size tested with PBE sits close enough to zero that the correction matters.

### The largest pieces common to every method

Each entry gives the signed component then the norm of the complete vector, both in eV/Å. For the tooth contact, sum all forces on the output fragment before taking either measurement. For the interior, measure just carbon 9511. For the two neural rows, average the four vectors before taking the norm. [Download the measurements](../reports/bevel-patches.json).

| Force model | Opening, 108 atoms | Norm | Extension, 117 atoms | Norm |
| --- | ---: | ---: | ---: | ---: |
| AIREBO | +0.38794 | 0.39241 | −0.00101 | 0.00179 |
| GFN2-xTB | +0.04416 | 0.04889 | −0.05814 | 0.06072 |
| AIMNet2, all pairs | −0.12764 | 0.14645 | +0.07644 | 0.08977 |
| AIMNet2, 15 Å | −0.13181 | 0.15153 | +0.09490 | 0.10492 |
| PBE-D3(BJ), def2-SVP | −0.07315 | 0.08839 | −0.04512 | 0.11754 |

All ten PBE calculations with analytic forces passed the energy check. The largest difference was 0.000220 eV/Å after rounding up. The smallest reported orbital gap across the 30 PBE evaluations was 5.028 eV. These checks tell us how well the derivatives agree with the chosen energy function. They cannot establish whether replacing the rest of a gear with hydrogen caps is adequate.

### Can the two pieces borrow each other's basis functions?

These are forces from differences of **energies** for a rigid relative translation. Each row uses the same geometry for its raw and corrected values. All columns of forces use eV/Å.

| Atoms | Basis | Grid | Raw | Adjustment | Corrected |
| ---: | --- | ---: | ---: | ---: | ---: |
| 25 | def2-SVP | 1 | +0.05579 | +0.01747 | +0.07327 |
| 62 | def2-SVP | 1 | −0.01329 | +0.01758 | +0.00429 |
| 62 | def2-SVP | 2 | −0.01729 | +0.02153 | +0.00424 |
| 62 | def2-TZVP | 1 | +0.00222 | −0.00064 | +0.00157 |
| 108 | def2-SVP | 1 | −0.07316 | +0.02163 | −0.05153 |

For the separate interior test the signed PBE force changes from +0.44924 at 17 atoms to +0.11740 at 64 and −0.04512 at 117. At 64 atoms, refining the grid gives +0.11770. Enlarging the basis gives +0.07231. The interior is one covalently connected fragment, outside the two-piece correction above.

### What happened farther from the cut?

These are projections in eV/Å on the same two axes. The most sensitive case was the 474-atom interior where the neural ensemble changed sign under a different treatment of long-range interactions. This diagnostic gives no basis for choosing which of those two answers is right.

| Motion | Shells | AIREBO | GFN2-xTB | AIMNet2, all pairs | AIMNet2, 15 Å |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open | 4 | +0.2757 | −0.0096 | +0.1006 | +0.1095 |
| Open | 5 | +0.2418 | −0.0151 | +0.8131 | +0.8002 |
| Open | 6 | +0.1608 | Check failed | +1.2491 | +1.2510 |
| Extend | 4 | −0.0057 | −0.0494 | +3.1237 | +2.2971 |
| Extend | 5 | +0.0002 | −0.0582 | Check failed | −1.6731 |
| Extend | 6 | −0.0009 | −0.0522 | +1.1100 | −5.4893 |

We checked 130 analytic projections. At the six-shell tooth GFN2-xTB missed the 0.005 eV/Å derivative threshold with 0.005248. Tightening its accuracy setting from 0.1 to 0.01 left the discrepancy unchanged to six decimal places. At the five-shell interior the all-pairs neural member 2 missed the 0.05 tolerance with 0.054124. Both discrepancies fell below those limits at ±0.001, ±0.004 and ±0.008 Å. We retain the original exclusions at ±0.002 Å, including the complete neural group on that case. The [raw archive](../reports/bevel-patch-data.json.gz) includes every step.

Two sites in one assembly, deliberately chosen for inspection, leave substantial uncertainty about the rest of the machine. Keep these structures together when using them as a diagnostic. A force comparison on a capped piece cannot decide how efficiently a moving gear transmits work.

## Read the paired force fields

The [standalone package](../cards/bevel-forces.md) carries the original coordinates, site order, bonds and AIREBO forces alongside member predictions. The full test assembly appears once per state. The additional control and all its fragments use a diagnostic split. The [array reader](../src/nanollm/bevel/crosscheck.py) checks the state identifier, hash of the original arrays and hash of the model outputs before yielding an item. It reads the requested range even when it crosses a shard boundary.

Build the package after both force studies finish. Replace `PIN` with the SHA-256 printed by the first command when checking a fresh build.

```sh
python scripts/bevel_force_package.py
python scripts/bevel_force_package.py --sha256 "$PIN"
```

```python
from pathlib import Path
from atompile.snapshot import Snapshot
from nanollm.bevel.crosscheck import predictions
from nanollm.bevel.forcecheck import resultant

db = Snapshot(Path("artifacts/experiments/bevel-forces"))
for p in predictions(db, offset=31, take=2):
    print(p.frame.info["state_id"], p.frame.positions.shape)
    print(resultant(p.frame.forces))
    print(resultant(p.forces))
```

Each printed vector is in nN in the original world coordinates. The single AIREBO vector is followed by four individual neural estimates. Use `resultant(p.forces).mean(axis=0)` before taking an ensemble norm.
