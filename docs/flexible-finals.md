# Can a selected gear hold its load when the teeth bend?

The model's two cuts change teeth 0 and 11 on [the repeated rim](five-brake-design.md). We want to know whether the new gear can hold every sampled load that the original can hold, and how close its input torque comes to the ideal. We will apply the [Loaded Mesh](loaded-mesh.md) static test to the same nominees as [Third Grid](third-grid.md). Those motion tests ask a different question about starts and delivered work.

## Freeze the comparison

The [protocol](../configs/flexible-finals.json) was written after the one model answer was public and before relaxing any of the new drawings. The historical reference measurements were already known. Take the two-cut model and search answers from the fine field selection and the league and local final drawings from [Eight Moves](eight-moves.md). Keep every nomination regardless of its direct-motion performance. If different methods nominate an identical oriented wheel, run it once and keep the names attached. Leave a missing nomination empty.

Take 32 of the original 256 input angles. Number the driver pitches from 0 to 15. In pitch `p`, choose the phase `(5*p) % 8` in sixteenths of a pitch, then the phase half a pitch later. This gives two points in each pitch and visits each sixteenth twice. At each angle apply both +925 and −925 pN nm to the follower. Sign refers to a static output moment. The 64 requests per drawing are related views of a single machine.

## Compare the same loaded positions

1. Use the original lightweight S8 and H16 pair with 13,880 atoms. The output hub is at (81.5, 0, −5.75) Å relative to the input. Seat each drawing independently with the rigid contact calculation. Repeat the bisection in the reverse order and compare both historical drawings with their saved seats.
2. Hold the driver at the specified angle. Give the output hub one angular degree of freedom. Allow the other atoms to relax using the same LAMMPS AIREBO energy, applied work, stopping criteria and checks as Loaded Mesh. Start every request from its own rigid seat. Keep stops and rejected solutions.
3. Repeat each new calculation in another process on the Spark and require exact agreement of every available coordinate and force. Audit each endpoint twice, including a comparison of force moments to energy differences. Reuse the original signed records on exactly matching historical drawings.
4. Report how many of Uniform’s usable poses each candidate retains and which it gains or loses. On the exact signed poses usable on both, compute the RMS deviation of input torque from half the signed load. Report it at the initial seats and after relaxation. Also split by direction and report a sensitivity check excluding extra carbon neighbors.

The **primary test** is the two-cut model against Uniform. Require usable Uniform poses in both directions, zero lost poses and a strictly smaller matched relaxed RMS error. Show full coverage separately. Other comparisons, including the historical Indexed drawing, are descriptive. Since different candidates can have different usable subsets, also compute all torques on the subset common to every drawing.

These are zero-temperature checks of local equilibria. They say little about a gear completing a turn, working at temperature or surviving repeated use. A stopped solver leaves a question open. We count it against coverage without assigning that gear an invented torque.

## Reference check on the Spark

Before any new measurements, a fresh minimization and energy audit at position zero under the positive load recovered the archived Uniform positions, forces and diagnostic records exactly. The solve took about 91 seconds with 620 energy evaluations. It rotated the follower by 0.04093 radians from its initial seat. A separate replay at index 2 under positive load recovered the recorded solver stop. Both are known controls.
