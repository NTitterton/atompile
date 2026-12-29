# Which body resists a pair of opposing loads?

Consider a gear that can receive torque from two contacts on opposite sides. It turns, and the contacts land on a new pair of sectors. A designer can remove material anywhere inside the rim. How much support must remain, and does a design with regular openings perform as well as a body carved one atom at a time?

Start with four [known drawings](five-loads.md#which-parts-count) on the same shafts. The reference has the same edited teeth as the other three and a solid interior. All three lighter designs fit a 90% mass limit. Each had a good score under a [twist with the outer rim held together](body-topology.md#six-designs-selected-for-the-twist-test). Here the rim is entirely free.

| Drawing | Interior | Pair mass, Da | Atoms in follower |
| --- | --- | ---: | ---: |
| `reference` | Uncut | 136,335.168 | 11,274 |
| `spring-ring` | Repeated openings | 122,643.563 | 10,255 |
| `spring-varied` | Varied openings | 122,318.586 | 10,140 |
| `updated-240318` | Cut site by site | 122,668.411 | 10,105 |

Pair mass includes the caps and the common S8 driver. Only the H16 follower is in this zero-temperature, static experiment. The 1,587 hub carbons are fixed. We check that every gear has identical support coordinates and identical applied forces at the same coordinates in all eight sectors.

## Try all four directions

Use an equal split of 1,000 pN nm between two sectors separated by 180°. Start with 0 and 4, then use 1 and 5, 2 and 6, and 3 and 7. Test each in both senses. Every push starts from the same relaxed zero for that body. After a push, relax again with the forces removed. A separate diagnostic shares the torque equally among **all eight** sectors. That result has no say in who wins.

Two sectors carry equal *nominal torques*. Their force vectors need not cancel. The coordinates of the load sites differ from one sector to the next. The resulting lateral force ranges from 3.63 to 7.65 pN for the four pairs. The shaft supplies a reaction. We record the actual moment on the deformed shape. This is a way to vary the direction of loading with the supports unchanged. It does not simulate two other gears or a moving contact.

Follow the [local deflection and return rules](rim-arcs.md#what-constitutes-a-local-pass). A gear must meet **all eight** signed requirements in the [brief](../configs/opposed-loads.json).

1. Check the initial state, loaded state and return for convergence, contacts and intact bonds.
2. Read deflection along the force at each loaded sector. Their average in the direction of loading must be 20–40 millidegrees. This is the displacement that enters the work done by the forces. Retain the readings at the other sectors too.
3. Require a return within 0.01 Å for **every atom**, with energy within 0.00001 eV of the original zero. Count unresolved attempts as misses.

Rank the passing bodies by pair mass. A return alone, a favorable load direction or a small mean error cannot compensate for a miss. These four designs form a calibration set. Use a separate search to find the mass limit of a new shape.

## Reproduce the test

Use the [serial build and potential](bevel-flex.md#reproduce-the-comparison) and the [original drawings](sector-flex.md#reproduce-the-drawing-list). Set `LIBRARY` to the pinned shared object and `STATES` to a new directory. The second pass rebuilds all states in reverse order of drawings, load locations and torque signs. The comparison checks the bytes of every coordinate and internal force. Use `plan --verify` to reproduce the spring predictions on the original environment. To rerun against existing public reports, use only verification when packing.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
script=scripts/workshop/opposed_loads.py
python "$script" plan --verify
plan=$(sha256sum reports/opposed-loads-plan.json | cut -d' ' -f1)
for step in measure repeat
do
  python "$script" "$step" --root "$STATES" --plan "$plan" --library "$LIBRARY" --workers 2
done
python "$script" pack --verify --root "$STATES" --plan "$plan"
python "$script" check --plan "$plan"
```

Only the last command is needed to rescore the archived observations. It does not call the simulator.

## What does the simpler model predict?

Apply the [carbon spring model](sector-flex.md) to these same four loads. Larger values indicate a stiffer path between the hub and the loaded sites. The entries are normalized stiffnesses in Å², with the spring constant for a direct carbon link set to one. Use them to predict an **ordering**. They do not directly give a deflection in millidegrees.

| Follower | 0 and 4 | 1 and 5 | 2 and 6 | 3 and 7 | All eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 295.10 | 289.69 | 294.73 | 299.23 | 339.66 |
| Repeated openings | 188.45 | 188.49 | 194.42 | 195.24 | 212.03 |
| Varied openings | 129.56 | 143.04 | 155.46 | 140.70 | 153.09 |
| Free cuts | 182.74 | 196.17 | 206.12 | 187.56 | 213.37 |

On the [frozen drawings](../reports/opposed-loads-plan.json), the regular openings have about 3.1% more stiffness than the free cuts in their weakest directions. Look at all eight sectors together and the free cuts lead by about 0.6%. We will check whether the relative order reverses in the atomistic results as well. Fewer atoms do not necessarily make a lighter part. The free cuts in this set leave 150 fewer atoms than the repeated openings and still weigh 24.848 Da more, counting hydrogen.
