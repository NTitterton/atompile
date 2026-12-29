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
