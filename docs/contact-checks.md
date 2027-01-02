# Contact Checks

Does a wheel still pass if you shorten the integration step? Which two atoms came closest, and were they on a tooth that changed? This companion to three direct contact studies keeps their sampling rules separate. The same tools reconstruct the parts and read the motor records for all three.

[Download Contact Checks](https://huggingface.co/datasets/nicktitterton/atompile/tree/contact-checks) to recover the raw measurements and reconstruct the closest atom pairs. The verified archive manifest SHA-256 is [`e030644a75c21db65698d22be256972fca2e4c2606775cf56ade1d2606506db8`](https://huggingface.co/datasets/nicktitterton/atompile/blob/7b216fda23d9ea96ffff349f81262651590bf77f/manifest.json).

## Choose a comparison

A case fixes the wheel, starting configuration and brake. Each entry in its pass pattern belongs to a different integration step, ordered from longest to shortest. A change such as `0110` means the answer changed twice. The middle two steps agree.

| Group in `matched` | Cases | Steps in fs | How it was chosen |
| --- | ---: | --- | --- |
| `opposite` | 2,600 | 5, 1.25 | [Opposite Teeth](opposite-teeth.md) tries 256 variants of 64 new drawings and four earlier controls at two openings and five closely spaced brakes. |
| `shared` | 1,408 | 5, 1.25 | [Shared Gains](shared-gains.md) checks all 128 starts at 925 pN nm on 11 wheels from six edits chosen by earlier simulations. |
| `disputed` | 195 | 5, 2.5, 1.25, 1 | [Brake Steps](brake-steps.md) rechecks every case where earlier steps disagreed on eight wheels. |
| `complete` | 795 | 5, 1.25, 1 | Brake Steps also includes five loads for each of 81 Uniform and 78 Cold starts that had passed all ten earlier trials. |

The 4,998 cases expand to 11,181 measurements. The `launches` splits are `opposite` (5,200), `shared` (2,816), `steps` (1,185) and `reference` (1,980). The last two join on the same 990 cases. The reference rows come from [Brake Tolerance](cold-loads.md#replay-all-eight-wheels). Counting these again would inflate the size of a pooled dataset. The other studies also have old controls. Each repeated run checks reproducibility and contributes no extra sample.

## Read a matched launch

Download the small disagreement table first. The archive includes answers. Keep related drawings, their rotations, step refinements and repeated controls together in a corpus split.

```sh
python scripts/download_tables.py contact-checks --table matched disputed --limit-mb 5
```

```python
from collections import Counter
from atompile import contact_checks as cc

db = cc.evidence()
cases = list(cc.matches(db, "disputed"))
assert len(cases) == 195
assert all(c["passes"][0] != c["passes"][2] for c in cases)
print(Counter(c["pattern"] for c in cases))
```

For the full launch records and source geometry, fetch the complete copy.

```sh
python scripts/download_experiments.py contact-checks
```

```python
from atompile import contact_checks as cc

db = cc.evidence("artifacts/experiments/contact-checks")
case = next(cc.matches(db, "disputed"))
keys = {k: case[k] for k in ("drawing", "start")}
rows = [
    item
    for group in ("reference", "steps")
    for item in cc.flights(db, group, brake=case["brake_pN_nm"], **keys)
]
rows.sort(key=lambda r: -r["step_fs"])
assert [r["passed"] for r in rows] == case["passes"]
for r in rows:
    print(r["step_fs"], r["status"], r["failures"], r["over_budget"])
```

`start` identifies the opening, motor and initial condition. A motor can finish and still violate a limit. Check `passed` before crediting the brake work. A start works across five settings only when that same start passes at every required setting. The short-step sample was selected from known outcomes, so its pass fraction says little about a randomly chosen wheel.

## Find a closest pair

The opposite-tooth study saves the state at minimum scaled separation. The atom with the shortest distance in angstrom can differ from the one with the lowest distance divided by its pair width. The reader rotates the cut wheels into the saved pose and checks every pair close enough to change the reported minimum. It identifies variable sites by changing each tooth alone in the reference drawing, including the new hydrogen caps.

```python
import json
import numpy as np

lab = cc.geometry(db)
sites = cc.variable_sites(lab)
row = next(r for r in cc.flights(db, "opposite", start=3, step=1.25, brake=925)
           if r["status"] == "completed")
wheel = lab.follower(row["drawing"])
a, b = cc.contact(lab.driver, wheel, sites, row)
near = json.loads(row["closest_record"])["closest"]
print(row["drawing"], row["closest_tooth"], a, b)
print(np.linalg.norm(a-b), near["r_over_sigma"], near["delta_from_floor_A"])
print(cc.replay(db)["results"])
```

The two arrays are driver and follower positions in angstrom. Atom indices in `closest` count from zero in the concatenated assembly, driver first. On a seated run a null `closest_tooth` means the atom belongs to the common geometry. An unseated run has no saved pose. The signed gap subtracts 0.68 times the pair width. A negative value violates the simulated clearance rule.

The replay checks every saved minimum frame, reassembles the three raw payloads, reproduces the selection masks and rebuilds the study scores. It performs no time integration. Establishing that a frame was the minimum across time still requires the trajectory calculation. These rigid contact tests cannot establish flexible response, wear, manufacturability or service life.
