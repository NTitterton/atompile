# AtomPile Gear Rims

Do all sixteen teeth have to look alike? Reconstruct a gear, change one tooth, calculate the stationary error on the original angle grid or compare a completed motion experiment against its control.

[Read the tables](https://github.com/NTitterton/atompile/blob/main/docs/gear-rims.md#from-the-released-tables) · [Small Rim](https://github.com/NTitterton/atompile/blob/main/docs/small-rim.md) · [Mixed Teeth](https://github.com/NTitterton/atompile/blob/main/docs/mixed-teeth.md)

**Public practice measurements.** The two tasks use the same eight-tooth driver and related sixteen-tooth followers. The size study compares nine smaller rims across four fixed interiors. The mixed study assigns one of four possible cuts independently to each tooth. Its search space contains 4,294,967,296 strings before checking balance. Only 21 mixed drawings received the full stationary checks and ten went on to motion.

At 10.4155 nm swept diameter, 18 of 36 smaller followers passed the isolated elastic test. None passed every required launch as well. Moving the axes 0.218 nm closer took the total from zero to 683 successes out of 2,304 matched starts across both drives. Of those, only seven used the steady torque motor. In the separate mixed-tooth study, the design chosen for low stationary error passed 103 of 128 starts against 111 for the best stationary repeated cut. All ten motion candidates missed at least one required start.

{{COUNTS}}

## Read a motion result

```python
from datasets import load_dataset

launches = load_dataset("nicktitterton/atompile", "launches", split="mixed",
                         revision="gear-rims", streaming=True)
for row in launches.take(5):
    print(row["body"], row["mount"], row["opening"], row["panel"],
          row["drive"], row["start"], row["status"], row["within_budget_pass"])
```

## Which observations go together?

* The two splits are related studies. `layouts` stores 61 names for 60 distinct parts. `mask963` and `963.240317-refresh-296` share one drawing. The `shared` flag identifies 128 launches that appear under both names. Count those only once. The `reused` flag marks another 256 starts from an earlier study.
* A launch fixes a design, mount, indexed starting pair, step size, motor, initial speed and direction. Keep 5 and 1.25 fs results paired. A passing run must meet the physical criteria and use at most 80 eV of supply. The latest measurements have one row for each requested launch, including failures. Raw results are in `result_json`.
* The `size` split includes isolated follower measurements. Each row of `trials` identifies a load history. Read `saved` rows at `offset` in `cycles` and `states`. An unfinished trial remains unresolved. Positions are in Å, internal AIREBO forces in eV/Å, deflections in millidegrees and torques in pN nm. The static test holds the hub fixed and moves the outer rim as a unit. Four trials repeat measurements also used in Compliance or Lighter Gears.
* In `mixed`, each `costs` entry retains both signed input errors for every local option at one driver angle. One tick equals 0.001 pN nm. `equilibria` holds whole-gear checks at 16 and 64 angles per driver pitch with both load signs. The 32-angle result reuses the even indices of the 64-angle grid.
* To construct a shape, take the intact H16 in `rotors`. Apply the tooth-specific `edits` first, then the interior cuts in `layouts`, both expressed in intact site IDs. `parts` gives the resulting geometry, bonds and mapping back to the original sites. Pair mass in mDa includes all added caps. Use the [geometry reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/gear_rims.py) and [scorer](https://github.com/NTitterton/atompile/blob/main/src/atompile/rim_results.py) to check your implementation.

The contact and motion models treat the two rotors as rigid. Testing compliance separately leaves the coupled response of a rotating, loaded, flexible gear open. These data do not establish service life or manufacturability. Keep related designs, histories and repeated starts together when splitting. Withhold the answers in `tasks` and all derived scores when testing prediction.

The drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We edited individual teeth and interiors, then capped cut bonds with hydrogen. Keep [the original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv) · [Load cycles](provenance/rules-compliance.json) · [Size rules](provenance/rules-small-rim.json) · [Tooth rules](provenance/rules-mixed-teeth.json)
