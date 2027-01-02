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
