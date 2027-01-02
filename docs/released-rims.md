# What happens when we take away the other gear?

On each of six followers, the same [seven close carbon pairs](close-carbons.md#which-pairs-also-appeared-in-isolation) appeared with and without a mating gear. An eighth pair appeared only at certain signed poses. For sites 1585 and 4124 on Uniform, the difference between the isolated and loaded states was more than 0.4 Å. Does removing the driver and load bring the wheel back to the same shape?

## Choose three positions

We chose three positions **after seeing the signed results**, before solving the release. At each, the [six wheels](flexible-finals.md#which-teeth-enter-this-test) met the original usability criteria under −925 pN nm. Each came with an endpoint containing all its atoms.

| Signed pose | Additional close pair on each wheel | Purpose |
| --- | --- | --- |
| `029-m` | None | Control with only the recurring seven |
| `000-m` | 3437 and 4072 | More common extra pair |
| `157-m` | 1585 and 4124 | This pair appeared in only six usable poses |

The labels identify separate starting states. We did not drive a wheel from one to the next.

## Release the load

Recover the rotation about the output axis from all its anchored carbon sites. Compare that angle with the recorded starting orientation and final shift. Undo the rigid turn on every output atom and remove the driver and applied torque. Check that the central atoms match the original supports within numerical tolerance. Leave all other atoms where the loaded state put them.

Relax the gear in isolation using the same optimizer and open boundaries as in [Close Carbons](close-carbons.md#reproduce-the-comparison). Compare the result with the **isolated state reached from the drawing**, using the same site IDs and no additional fit. If the checks pass, count a return only when both of these conditions from the [protocol](../configs/released-rims.json) hold.

* No atom moves more than 0.01 Å between the two isolated results.
* Their potential energies differ by at most 0.0001 eV.

Keep all eighteen trials in the denominator. A small change at a cutoff can change the pair list independently of these tolerances. Repeating the solves in reverse order checks numerical repeatability on one host. The comparison concerns stationary states under one potential. It cannot measure the time required to unload, heating, wear or a barrier between states.

## Repeat the release

Use the [same two public archives](close-carbons.md#reproduce-the-comparison). The [reader](../src/atompile/released_rims.py) matches each state to the earlier measurement and resolves its own local atom numbering and axial angle. It requires the same seven recurring pairs and any selected additional pair before and after undoing the rotation. The largest hub adjustment before reclamping was 1.64 × 10⁻¹⁴ Å or less on the Spark.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tool=scripts/workshop/released_rims.py
python "$tool" seats
python "$tool" check
```

The first command checks the 18 starting conditions. The second uses the recorded release coordinates. To repeat the optimization use the [same LAMMPS setup](bevel-flex.md#reproduce-the-comparison) as for the isolated controls on the same platform. Give the [solver](../src/nanollm/workshop/released_rims.py) an unused directory.

```sh
for stage in measure repeat verify
do
    python "$tool" "$stage" --library .local/build/force/liblammps.so \
        --root runs/repeat-releases || exit 1
done
```

For a new recording in a checkout without result files, run `pack` before `verify`. The solver takes its preconditioner from the original drawing. It takes the initial coordinates for its first energy evaluation from the loaded state. Both isolated calculations have the same fixed hub, zero applied force and torque, and no other gear.

[Released Shapes](released-shapes.md) describes how to look up a site in all four configurations and recover the measurements without a force engine.

## Which gears came back?

**Six of the 18 releases matched the isolated control within both tolerances.** Every optimization passed the numerical checks. The [results for all 18](../reports/released-rims.json) include site IDs, energy differences and distances. These positions were selected from earlier measurements. Their return counts need not reflect the rest of the rotation.

| Starting pose | Returned | Largest change at any atom | Change in potential energy for cases outside tolerance |
| --- | ---: | ---: | ---: |
| `029-m`, no extra pair | 5 of 6 | 0.276 Å | +0.0129 eV |
| `000-m`, common extra pair | 1 of 6 | 0.829 Å | −0.0075 to +0.0492 eV |
| `157-m`, rarer extra pair | 0 of 6 | 0.422 Å | −0.1050 to −0.1031 eV |

At `029-m` the exception was the Eight Moves designer. At `000-m` only Indexed returned. The biggest change was on the Two Cuts designer’s wheel at `000-m`. A hydrogen moved 0.829 Å between the two isolated endpoints. The movement extended through the carbon structure too. The largest carbon displacement was 0.646 Å, at site 3699.

At `157-m` **all six reached a lower potential energy** than when relaxed from the drawing. In each case at least 4,401 atoms differed by more than 0.01 Å. Sites 1585 and 4124 remained within 2 Å of each other. On Uniform they were 2.41296 Å apart in the original isolated control, 1.99969 Å under load and 1.99989 Å after release. Such a small margin at a distance cutoff makes the actual coordinates important. It cannot establish that a bond formed.

A change in the list of close pairs would have missed **five of the twelve** differences. In those five releases the two isolated results had exactly the same list. In the other seven cases the list grew by one pair, six times at `157-m` and once at `000-m`.

The two runs on the Spark gave identical positions, forces, energies and decisions even when we reversed the order of the 18 solves. Recomputing the forces and energies with a different ordering of atoms in LAMMPS also passed the endpoint tolerances. These are repeats on the same host using the same potential. The lower energies show that a direct relaxation from a drawing can miss other stationary states. They leave open whether a moving wheel would reach those states.

[Load both shapes again](reloaded-rims.md) with exactly the same driver and shaft angles to test whether preparation changes the torque measurement.
