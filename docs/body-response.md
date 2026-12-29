# Which openings let a lighter gear resist twist?

Cutting through the body of H16 saved [10% of the gear pair’s mass](body-cuts.md). Two drawings with almost the same network connectivity lost very different amounts of stiffness. Here we ask whether giving the bonds a **direction** helps choose a stiffer design at that same mass limit.

We developed this test after seeing the [original measurements](body-cuts.md#what-did-the-lighter-body-cost-in-stiffness). We use those three drawings to check the idea, then choose two designs to measure. No language model participates. All of these examples belong to the practice set.

## What did direction change?

| Body from the first search | Connectivity | Spring score | Measured stiffness at ±0.1° |
| --- | ---: | ---: | ---: |
| Shims reference | 100% | 100% | 100% |
| Regular openings | 88.93% | 56.27% | 58.78% |
| Varied openings | 88.10% | 45.62% | 45.19% |

Each column uses its own value on the original H16 as 100%. On these two known cases, an estimate of the work needed to twist a network of springs comes closer to the [measured losses](../reports/body-proxy.json) than the connectivity score does. Changing the weight on the longer springs from 0.25 to 0.1 or 0.5 keeps the regular score between 56% and 57% and the varied score between 45% and 46%. Three drawings give little evidence about any other shape.

### What the score means

Leave the carbon centers at their initial coordinates. Put a spring of unit stiffness on each C–C bond. Join every pair of carbons **two bonds apart** by one spring of stiffness 0.25, counting each pair just once. This makes a change of bond angle costly. It is a convenient approximation with no material calibration. Hydrogen counts toward mass and clearance but has no spring in this model.

Hold all carbons within 10 Å of the axis fixed. At 40 Å and beyond, prescribe the displacement per radian $(-y,x,0)$ for a small twist around the z-axis. Solve for the displacement $u$ of each remaining carbon that minimizes

$$
S = \sum_{ij} w_{ij} \left[(u_i-u_j)\cdot\hat{r}_{ij}\right]^2.
$$

Here $\hat{r}_{ij}$ points along the original link. The spring energy for a small angle $a$ is $S a^2/2$ in units set by the arbitrary direct spring constant. The [solver](../src/nanollm/workshop/body_response.py) checks the force residual and the reaction torque on each clamp. It excludes a singular or unbalanced response from parent selection and records the reason. The unscaled value in `score_A2` is in Å², with radians dimensionless. The separate LAMMPS measurements include hydrogen and use no artificial spring energy.

The direct springs account for just 2.7% to 3.5% of this squared-extension sum on the pilot shapes. The longer springs carry most of the signal. The absolute score depends strongly on their weight. Treat the ratio to the original as a ranking aid.

## Which designs get a mechanical test?

1. Reproduce the [first 1,536 proposals](../reports/body-search.json) exactly. Score all 610 eligible entries. Record the best on each old branch including the shared grid. These reordered lists answer what could have been found without changing a single proposal.
2. Start **two new searches** from the same 512 circular proposals. Each can retain any of the 93 eligible starters that has a valid spring score. Each gets 512 attempts. One can vary the openings in opposite pairs or individually, the other keeps identical circles evenly spaced. Use the [original edits and mass checks](body-cuts.md#what-evolved). There is no preference for a particular appearance.
3. Choose a parent uniformly from the twelve highest spring scores, breaking ties by lower pair mass and then earlier proposal. Start a fresh generator with seed 240317 in each branch. Reject a repeated carbon deletion set within that branch or its starting grid. A drawing on one branch cannot steer the other.
4. Take the highest score available to **each new search** even if one of the older drawings scores better. Keep these two choices fixed for the full calculation. Compare each with its equivalent from the first search and with the original H16.

The target for this exercise is **at least 80% of the original torsional stiffness at no more than 90% of the original pair mass**. Here “original” always means the [Shims configuration](shims.md) with its existing tooth edits. Use the difference of the holding torques at ±0.1° as the primary measure, and check at ±0.2° and by energy curvature. Report all five endpoints including zero. Require both pairs of endpoints and the center to meet the same strict [force and contact checks](body-cuts.md#why-there-are-two-twist-reports) before judging a shape. Reuse the reference and both earlier measurements without refitting. These are static tests of an isolated gear. They cannot tell us how much torque the whole machine transmits or when the gear will fail.

## Which cuts did the spring model choose?

On **the existing proposals**, the highest spring score on the regular branch was 57.04% of the reference. For the varied branch none of its 311 additional eligible designs improved on the shared starting grid’s 56.80%. The best starter by this measure was number 68.

Changing the parent selection led to different openings. The regular search moved from circles centered 2.493 nm from the shaft axis to smaller circles at 2.149 nm and a different angular position. The varied search kept three pairs of ellipses. It found a lighter body that scored higher on twist than the new regular one despite scoring lower on connectivity.

| New search | New eligible | Chosen index | Pair mass, Da | Saved | New H | Spring score vs original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | 125 | 2492 | 122,643.563 | 10.04% | 422 | 60.02% |
| Varied | 265 | 2020 | 122,318.586 | 10.28% | 384 | 66.05% |

Both scores fall short of 80%. Changing the longer spring weight to 0.1 or 0.5 keeps the same ordering and moves each by less than 0.3 percentage point. All 1,000 eligible proposals across the five blocks gave a balanced spring solution. The [recorded choices](../reports/body-screen.json) fix both new geometries before evaluating the [atomistic stiffness](../scripts/workshop/check_bodies.py). The following comparison uses both choices.

## Did the better spring score predict the stiffer gear?

**It picked a better design in each family and got the order between families wrong.** In the [new atomistic measurements](../reports/body-endpoints.json) the regular design kept 61.53% of the original stiffness. The varied one kept 58.07%. The latter was 325 Da lighter but 5.61% less stiff than the new regular design. Neither met the 80% target.

| Shape | Pair mass, Da | Spring prediction | Measured at ±0.1° | Measured at ±0.2° | Change from first design in family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular, first | 122,569.712 | 56.27% | 58.78% | 58.77% | — |
| Regular, new | 122,643.563 | 60.02% | **61.53%** | 61.49% | +4.67% |
| Varied, first | 122,686.300 | 45.62% | 45.19% | 45.17% | — |
| Varied, new | 122,318.586 | 66.05% | **58.07%** | 58.08% | +28.51% |

The last column measures the relative change in stiffness at ±0.1°. The new varied design saves a further 367.714 Da and gains 12.88 percentage points of the original stiffness. The regular design gains 2.74 points but adds 73.851 Da. These are paired searches with one common seed.

The spring score is especially optimistic about the new varied design, overestimating it by 7.97 percentage points. Those springs were applied at the drawing positions. The atomistic solver allows relaxation and includes the hydrogen caps, changes of bond angle and additional interactions. We have not isolated the source of the error. The [next experiment](body-topology.md) allows direct edits to the carbon sites and again checks every selected design.

### How the measurements were checked

[Both new designs were public](https://github.com/NTitterton/atompile/commit/14b184037287612092439dfc3ed76cb40a042590) before the atomistic runs. Two of the ten initial solves missed the first force target. Every endpoint met the stricter 0.000025 eV/Å threshold after refinement. The largest additional site displacement was under 0.000194 Å. No original bond was lost by the contact check. The count of extra close pairs remained three C–C, 28 C–H, and 22 or 23 H–H per endpoint. The energy and torque estimates of stiffness differed by at most 0.24%. A full repeat on the same Spark matched the recorded results.

```sh
python scripts/workshop/check_bodies.py --check reports/body-endpoints.json
python scripts/workshop/check_bodies.py --verify reports/body-endpoints.json
```

The first command checks the stored forces, angles, choices and summaries without a new simulation. The second repeats the [same LAMMPS build and procedure](body-cuts.md#why-there-are-two-twist-reports), including the initial attempts.

## Reproduce the choices

Run from the repository root with the base package installed. The second command repeats the original search and both new searches on CPU, then checks the entire uncompressed history. To record elsewhere, replace `--verify` with `--record` and supply unused paths for both files.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/screen_bodies.py --pilot --verify reports/body-proxy.json
python scripts/workshop/screen_bodies.py --verify reports/body-screen.json \
  --history reports/body-programs.json.gz
```

The [2,560 proposals](../reports/body-programs.json.gz) form one JSON list in gzip format. The first 512 contain the original grid. Four more blocks of 512 give the original varied and regular searches followed by the new varied and regular searches. Within each, the parent index is global and zero-based. The [slot convention](body-cuts.md#reproduce-the-geometry) is unchanged. Rejected proposals have a reason. Each eligible suggestion has a response or an explicit solver error. Distinct proposals on different branches can converge on the same carbon cuts. Group by `carbon_sha256` before splitting by geometry.

```python
import gzip
import json
from pathlib import Path
from nanollm.workshop.body_cuts import recover

with gzip.open("reports/body-programs.json.gz") as f:
    proposals = json.load(f)
designs = json.loads(Path("reports/body-screen.json").read_bytes())
for name in ("ring", "selected"):
    choice = designs[name]
    driver, follower = recover(designs, name)
    print(name, choice["id"], proposals[choice["id"]]["proxy"], len(follower.atoms))
```

Keep [Tom Moore’s license](../third_party/Diamond_Machine_Parts.LICENSE) with any exported drawings. The new measurements follow [the data terms](../RELEASE.md#licensing-and-attribution).
