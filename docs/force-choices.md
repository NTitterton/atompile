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
