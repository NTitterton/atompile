"""Flexible, finite-temperature spin-down diagnostic independent of static policy training."""

import tempfile
from pathlib import Path

import numpy as np

from .geometry import Bearing, bonds
from .lammps import Simulator, initialization, tables, write_data
from .mechanics import EV_PER_ANGSTROM_TO_NN

OMEGA = 0.5  # rad/ps
DT_PS = 0.00025
WARMUP = 2000
STEPS = 8000
STRIDE = 40
LOAD_NN = 4.0


def clamps(b: Bearing):
    # Immobilize only the two rim carbon planes on the sleeve.
    _, outer = b.parts()
    mask = (outer.numbers == 6) & np.isclose(abs(outer.xyz[:, 2]), b.sleeve.span / 2)
    return np.flatnonzero(mask) + b.shaft.size


def spin_script(
    b: Bearing, temperature: int, seed: int, warmup=WARMUP, steps=STEPS, field="airebo"
):
    if not (
        1 <= temperature <= 500
        and 1 <= seed <= 100_000_000
        and warmup > 0
        and steps >= STRIDE
        and steps % STRIDE == 0
    ):
        raise ValueError("Invalid spin conditions")
    fixed = " ".join(str(i + 1) for i in clamps(b))
    return (
        initialization(b.shaft.size, field)
        + f"""group fixed id {fixed}
group mobile subtract all fixed
fix pin fixed setforce 0 0 0
variable applied atom mass*{LOAD_NN / EV_PER_ANGSTROM_TO_NN:.16g}/mass(shaft)
variable external atom -x*v_applied
fix side shaft addforce v_applied 0.0 0.0 energy v_external
fix_modify side energy yes
timestep {DT_PS}
thermo 100
thermo_style custom step pe fnorm fmax
thermo_modify norm no format float %.16g
min_style fire
min_modify dmax 0.05
minimize 0 0.005 2500 2500
reset_timestep 0
timestep {DT_PS}
velocity mobile create {int(temperature)} {int(seed)} mom yes rot yes dist gaussian
fix evolve mobile nve
fix bath mobile langevin {int(temperature)} {int(temperature)} 0.05 {int(seed) + 7919} zero yes
compute heat mobile temp
thermo_style custom step pe c_heat
run {int(warmup)}
unfix bath
reset_timestep 0
velocity shaft zero linear
velocity shaft zero angular
variable cx equal xcm(shaft,x)
variable cy equal xcm(shaft,y)
variable cz equal xcm(shaft,z)
variable vx atom -(y-v_cy)*{OMEGA}
variable vy atom (x-v_cx)*{OMEGA}
velocity shaft set v_vx v_vy NULL sum yes units box
variable angular equal angmom(shaft,z)
variable inertiaZ equal inertia(shaft,zz)
thermo {STRIDE}
thermo_style custom step etotal v_cx v_cy v_cz v_angular v_inertiaZ
thermo_modify norm no format float %.16g
run {int(steps)}
write_dump all custom final.dump id type x y z modify sort id format float %.16g
"""
    )


def spin(sim: Simulator, b: Bearing, temperature: int, seed: int, *, warmup=WARMUP, steps=STEPS):
    parts = b.parts()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root, parts, sim.field)
        output = sim.run(
            root, spin_script(b, temperature, seed, warmup, steps, sim.field), timeout=900
        )
        minim, warm, series = tables(output)
        final = np.loadtxt(root / "final.dump", skiprows=9)
    if (
        series.shape != (steps // STRIDE + 1, 7)
        or not np.array_equal(series[:, 0], np.arange(0, steps + 1, STRIDE))
        or not np.isclose(series[0, 5] / series[0, 6], OMEGA, atol=1e-7)
        or not np.isfinite(final).all()
        or not np.array_equal(final[:, 0], np.arange(1, sum(map(len, parts)) + 1))
    ):
        raise RuntimeError("Incomplete trajectory or incorrect starting rotation")
    edges = np.vstack([bonds(parts[0]), bonds(parts[1]) + len(parts[0])])
    xyz = final[:, 2:]
    lengths = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
    radial = np.linalg.norm(series[:, 2:4], axis=1)
    retained = series[:, 5] / series[0, 5]
    return {
        "id": b.key,
        "load_nn": LOAD_NN,
        "temperature_k": temperature,
        "seed": seed,
        "minimization_steps": int(minim[-1, 0]),
        "end_force_norm_ev_a": float(minim[-1, 2]),
        "warm_end_temperature_k": float(warm[-1, 2]),
        "energy_range_mev_per_atom": float(np.ptp(series[:, 1]) * 1000 / len(xyz)),
        "max_offset_angstrom": float(radial.max()),
        "max_axial_drift_angstrom": float(abs(series[:, 4] - series[0, 4]).max()),
        "max_final_bond_angstrom": float(lengths.max()),
        "tail_momentum_ratio": float(retained[-max(1, len(series) // 4) :].mean()),
        "time_ps": (series[:, 0] * DT_PS).tolist(),
        "total_energy_ev": series[:, 1].tolist(),
        "shaft_center_angstrom": series[:, 2:5].tolist(),
        "lz_amu_a2_per_ps": series[:, 5].tolist(),
        "izz_amu_a2": series[:, 6].tolist(),
        "final_xyz_angstrom": xyz.tolist(),
    }
