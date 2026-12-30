# Can a light compliant gear drive a brake?

[Balanced Rim](balanced-rim.md) found 36 drawings that meet both a tight mass budget and an alignment requirement. Some might bend correctly but fail to start. Others could transmit power while behaving too stiffly or too softly. Before opening the load results, choose **three drawings** to try both tests.

## Pick three drawings

Start with the [published geometry list](../reports/balanced-rim-plan.json). Keep the 975 follower profile, a swept diameter of 10.4155 nm, and the same S8 driver. Count both gears and all hydrogen. Require at most 82.5% of 136,335.168 Da, with the follower center within 0.05 Å of both the shaft and the intact reference center. Check the individual tooth and interior edits as well.

Use **CD** as a reference. These were the two [restored carbon chains](five-chains.md#how-many-chains-were-necessary) that gave the lightest passing subset with the larger rim. On the new rim this same repair meets the geometric limits. The load results were unknown at selection. Choose two challengers among the 17 eligible bodies outside the original five-chain subsets.

| Drawing | Rule | Pair mass (Da) | Offset from shaft (Å) | Spring coefficient (Å²) | Follower inertia (Da nm²) |
| --- | --- | ---: | ---: | ---: | ---: |
| Light | Lowest mass | 112,304.655 | 0.04440 | 271.57465 | 690,233.12 |
| CD | Reference | 112,412.754 | 0.04927 | 279.16747 | 690,652.51 |
| Stiff | Highest predicted stiffness | 112,474.825 | 0.04679 | 279.13388 | 691,015.24 |

The [three chosen structures and both mountings](../reports/compact-drive-plan.json) are fixed. “Stiff” leads among the 17 new interiors. CD has a slightly higher spring coefficient. All three have identical outer surfaces, and the largest moment of inertia exceeds the smallest by just 0.113%. Even a small change in inertia might affect a start near the load limit. The rigid test cannot detect any difference in how the gears bend.

Break a tie with the other objective, then smaller center offset and finally the carbon identifier. The spring calculation is a selection aid. A true static pass requires two deflection and return cycles in the [flexible simulation](balanced-rim.md). Both tests operate on the same finished drawing. The drive starts from the nominal rigid geometry.

## How much can it transmit?

Use the [Small Rim trials](small-rim.md) at a brake setting of 925 pN nm. Try the original spacing of 8.1500 nm and a closer spacing of 7.9320 nm with the same axial offset and tooth registration. At each mounting use both motors. Each motor must start on every one of eight teeth in both directions from rest and in motion. A start counts only when it passes at **both 5 and 1.25 fs**, including the 80 eV energy limit. Repeat all 768 launches in a second pass on the same Spark with the order of groups reversed.

The primary challenge is a fully compliant pair with **64 passing starts on one mounting**. The same mounting must work with both motors. Also report each motor separately. For every qualifying pair, compare the smallest mean opposing torque over all starts and timesteps. Show the minimum power and largest input energy too. The limiting starts can differ. Report pass counts and mean work with failed starts assigned zero even if nothing qualifies.

It is useful to separate the effects of mass from the effects of shape. All three drawings have identical atomic coordinates in the active contact region. In the rigid equations, changing these interiors can change the follower’s rotational inertia. Only the separate flexible test can tell whether differences between the spokes affect bending. Passing both would leave moving contact under deformation and service lifetime open.

## Repeat the calculation

Use the [native kernels](../AGENTS.md#which-native-code-do-i-need) from the same build as Five Loads. Replaying published motion needs only the drawings, schedule and saved launches. A fresh run uses a private empty directory in `STARTS`. Keep the original [nominees](../reports/balanced-rim-plan.json) and [edit history](../reports/balanced-rim-cuts.json.gz). For a new plan, use `--record` with a fresh report destination. Check an existing one as follows.

```sh
compact_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
script=scripts/workshop/compact_drive.py
python "$script" plan --verify
plan=$(compact_digest reports/compact-drive-plan.json)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mount in fixed closer
do
  for action in measure repeat
  do
    python "$script" "$action" --root "$STARTS" --mount "$mount" --plan "$plan" --workers 2
  done
done
python "$script" pack --plan "$plan" --root "$STARTS"
python "$script" verify --plan "$plan" --root "$STARTS"
python "$script" check --plan "$plan"
```

Use `pack` only with fresh report destinations. The two mounts occupy disjoint files. Each of the 96 groups contains both drives and all four starts on one tooth at one timestep. A retry checks the identity of any file already present. Both passes must produce identical groups.

To join the [motion](../src/nanollm/workshop/compact_drive.py) and [compliance](../src/atompile/balanced_rim.py) results, supply both checksums to the [joint scorer](../src/atompile/compact_drive.py). Use `--record` for a fresh report and `--verify` to reproduce an existing result.

```sh
python "$script" grade --plan "$plan" --verify \
  --motion "$(compact_digest reports/compact-drive-motion.json)" \
  --balance "$(compact_digest reports/balanced-rim.json)"
```

## What happened on the brake?

None of the three gears met the 64-start requirement. Moving the shafts 0.218 nm closer eliminated early collisions, but the torque motor could rarely keep a steady speed within the mechanical limits. The best combined result was **21 of 64** for CD. The only torque-driven start to pass at both timesteps was on Light, opening 1, already moving in reverse.

| Drawing | Spacing (nm) | Speed drive / 32 | Torque drive / 32 | Combined / 64 |
| --- | ---: | ---: | ---: | ---: |
| Light | 8.1500 | 0 | 0 | 0 |
| CD | 8.1500 | 0 | 0 | 0 |
| Stiff | 8.1500 | 0 | 0 | 0 |
| Light | 7.9320 | 18 | 1 | 19 |
| CD | 7.9320 | 21 | 0 | 21 |
| Stiff | 7.9320 | 20 | 0 | 20 |

At the larger spacing, 35 of the 96 speed-driven starts ended in collisions at each timestep. All 61 that finished missed the clearance, phase and support requirements. At the closer setting every speed-driven start finished. All 37 failures there missed the clearance requirement and 25 also exceeded the support limit. On torque drive at the closer setting, 88 of 96 missed the settling requirement at 5 fs and 91 of 96 at 1.25 fs. These counts include starts with several faults. No start failed the energy cap alone.

The [launch report](../reports/compact-drive-motion.json) and [all raw starts](../reports/compact-drive.json.gz) cover 768 launches and 245,241,083 integration steps per pass. The reverse group order reproduced all records exactly. Even a perfect result in the separate bending test would leave every drawing short of the joint target.

## Does any drawing meet both requirements?

**CD alone passed the static test.** Its peak twist was 39.91450 millidegrees. Light reached 40.67279 and Stiff reached 40.09227, both beyond the 40 millidegree limit. CD's best 21 starts out of 64 came entirely from speed control at the closer setting. Even counting the speed drive on its own leaves eleven missed starts.

The [joint score](../reports/compact-drive.json) leaves guaranteed torque **undefined** for each drive and mounting. A missing qualification at the tested brake setting does not tell us the largest brake setting the gear could handle. The two tests use the same drawing with separate mechanical assumptions. They tell us nothing about simultaneous flex and motion.
