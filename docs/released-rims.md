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
