# Does a passing gear depend on the force model?

The [five-chain repair](reinforce.md#how-much-material-did-the-lightest-pass-need) has about **0.31 millidegrees of margin** against an upper deflection limit of 40. Two runs with the same solver can reproduce such a margin while sharing the same physical assumptions. How much would the motion change if we gave the **same atoms** different rules for interacting?

## A matched test on seven shapes

Use one geometric drawing for each row. Relax each one from the drawing separately for every force model. Measure the change in angle from its **own** unloaded equilibrium. Use two complete cycles in each direction with the [original tolerances](compliance.md#the-design-brief). The signed torque magnitude is 1,000 pN nm. Test recovery after each release. Keep the same 0.5° limit on absolute angle from the drawing, including the initial relaxation. A numerical stop leaves a result unresolved.

| Drawing | What changes |
| --- | --- |
| Reference | Tooth cut 963 on a full H16 body |
| Ring | [Six regular openings](body-cuts.md) |
| Lighter | [Search step 296](lighter-gears.md#how-light-was-the-best-passing-pair), a compliance pass |
| Thinner | Search step 434, a gear that bends too far |
| Traded | Same composition as step 434 with 72 carbon sites removed and 72 restored |
| Reinforced | The traded body with [five chains added](five-chains.md) |
| Small | The step 296 body with [smaller teeth](small-rim.md#how-small-could-a-compliant-follower-be), profile 975 |

All original results were available when we wrote the [comparison plan](../configs/force-choices.json). Reproduce those measurements as controls. Report how many pass with each force model and identify the lightest pairs that pass with both primary models. The mass includes S8 and the terminal hydrogens. The calculation loads the isolated H16 follower.

## Change one part of the interaction

Our primary comparison uses **AIREBO** and **AIREBO-M**. The second uses a Morse interaction in place of the Lennard-Jones term. Keep the recommended cutoff factor of 3.0. See the [LAMMPS description and parameter advice](https://docs.lammps.org/pair_airebo.html#description). The two models share much of the same physics. Agreement would make a design less sensitive to this one choice.

Three diagnostic runs help locate sensitivity. Starting from AIREBO, disable the Lennard-Jones term alone or disable the torsion term alone. Separately use the [second-generation REBO parameters](https://docs.lammps.org/pair_airebo.html#description). These checks have no vote in the primary comparison.

For each saved position, inspect the original carbon graph. Two carbons that approach within 2 Å may already be joined through a common neighbor. Others may belong to distant parts of the gear. Record their identities, distance in space and shortest route in the drawing. Proximity does not establish that a bond has formed.

These tests use an isolated gear with constrained supports at zero temperature. They can expose a ranking that depends on the force field. Physical validation would require independent evidence.

## Which designs passed both models?

**Only the ring passed both.** Its pair weighs 122.570 kDa, 10.10% less than the full reference and 7.67% more than the lightest AIREBO pass in this set. The six openings gave it enough compliance under the first model and enough stiffness under the second. The full body was too stiff under AIREBO.

The table gives maximum deflection along the applied torque in millidegrees. All four loaded angles must lie between 20 and 40 and every release must pass. Read the [complete comparisons](../reports/force-choices.json) for the signed readings and [raw measurements](../reports/force-choices.json.gz) for the solver histories.

| Drawing | Pair mass (kDa) | AIREBO | AIREBO-M |
| --- | ---: | ---: | ---: |
| Reference | 136.335 | 18.816, fail | 21.321, pass |
| Ring | 122.570 | 32.007, pass | 37.802, pass |
| Lighter | 115.154 | 37.550, pass | 41.781, fail |
| Thinner | 113.514 | 41.687, fail | 47.088, fail |
| Traded | 113.514 | 40.438, fail | unresolved |
| Reinforced | 113.837 | 39.685, pass | unresolved |
| Small | 113.904 | 37.549, pass | 41.781, fail |

The two gear pairs built around the same step 296 body had nearly identical peak deflections despite the change in tooth size. Both exceeded the limit under AIREBO-M. Their worst release errors in that model were below 0.000015 Å. An excellent return by itself would have hidden the excessive bending.

The traded and reinforced gears hit the **0.5° guard during the initial relaxation** in AIREBO-M. Both also failed force and torque checks. The remaining angles at the guard cannot tell us how much either gear would flex about a valid unloaded equilibrium. Those entries count against the number qualified and remain unresolved. The [two-chain comparison](paired-chains.md) tests a related group at one fixed mass.

### What did the three diagnostics show?

Removing explicit torsion alone moved the reinforced gear from 39.685 to 40.340 millidegrees. Three of seven passed. With the Lennard-Jones term disabled, only the reference passed, the ring exceeded 40 and five drawings reached the angle guard before loading. The REBO runs gave the same three groups. None of these diagnostic choices affects the primary count.

All 35 calculations ran twice on the same Spark. The [independent force checks](../reports/force-choices-audit.json) cover 315 states with 3,021,030 atom records. The largest energy difference on rechecking in drawing order was below 0.000000001 eV. Among 963 occurrences of additional close carbon pairs, every pair shared a neighbor in the original graph. No topologically distant pair crossed that distance threshold. We count a repeated close contact once at each saved position.

## Reproduce the comparison

[The lineup](../reports/force-choices-plan.json) gives the atom order by digest, the starting measurements and all 35 assignments. To check these first, run the plan stage. A complete new calculation needs the [serial MANYBODY build](bevel-flex.md#reproduce-the-comparison) and the original parameters for all three potential files in the LAMMPS distribution. Define `LIBRARY` as its shared library and `STATES` as a fresh work directory. Plain `check` reads the public reports without reoptimizing the structures.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NANOLLM_COMPARE=lammps-stable_22Jul2025_update3/potentials
script=scripts/workshop/force_choices.py
python "$script" plan --verify
plan=083be7cb0334a718ecdf297d53cc47fbac1d6f33ab120a2b8108105fb1e13f7f
set -- --plan "$plan" --library "$LIBRARY" --root "$STATES" --parameters "$NANOLLM_COMPARE"
python "$script" measure "$@"
python "$script" repeat "$@"
python "$script" pack "$@" --verify
python "$script" check --plan "$plan"
```

When starting with empty output paths, use `--record` before `--verify` at plan and pack. The measurement rounds can be split with `--start` and `--end`, counting the assignments from zero and excluding the end index. Require identical repeated coordinates and forces in each folder before combining results.

The [force test](../tests/test_force_choices_measure.py) uses two separate ethane molecules. On a single molecule all the sites lie within three bonds of one another, so several force settings returned the same energy. With two molecules, all five settings returned distinct energies on the Spark. Each agreed with its energy derivative to within 0.000001 eV/Å along the tested coordinate.
