"""Trusted LAMMPS templates. Inputs from a model are numeric geometry, never scripts."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Atoms, Bearing

POTENTIAL_SHA256 = "5204da703cce106d3290221d016faa773608c61dd541a4e9efe22f892b0e4bcd"
INTERLAYER = {
    "kc": ("kolmogorov/crespi/full", "CH_taper.KC"),
    "ilp": ("ilp/graphene/hbn", "BNCH.ILP"),
}
CHECKSUMS = {
    "CH.rebo": "70b77656397c0468631af41883d3b781f30432189f749eb0c3d724141055cbd4",
    "BNCH.ILP": "97ed9ec3d1d687a90a969dbfff848fe958ea7eb49e3f13f4ccd60c6218abfab8",
    "CH_taper.KC": "b4210f8e304d13d5378f6c8e870bae5387c075eb89ccfbb9bc3a388d7b33a46f",
}
# (x, y, additional axial offset) in Å. First is coaxial, next three probe load support.
PROBES = ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.2, -0.6), (-0.16, -0.12, 0.6))
SAMPLES = 73


@dataclass(frozen=True)
class Simulator:
    binary: Path
    potential: Path
    field: str = "airebo"

    @classmethod
    def local(cls, field="airebo"):
        if field != "airebo" and field not in INTERLAYER:
            raise ValueError("Unknown C/H force field")
        exe = Path(os.getenv("NANOLLM_LMP", ".local/build/lammps/lmp"))
        ch = Path(os.getenv("NANOLLM_CH", "lammps-stable_22Jul2025_update3/potentials/CH.airebo"))
        if not exe.is_file() or not ch.is_file():
            raise FileNotFoundError("Set NANOLLM_LMP and NANOLLM_CH. See project-design.md.")
        if hashlib.sha256(ch.read_bytes()).hexdigest() != POTENTIAL_SHA256:
            raise ValueError("Potential file differs from the pinned CH.airebo")
        return cls(exe.resolve(), ch.resolve(), field)

    def run(self, directory: Path, script: str, timeout=900) -> str:
        if self.field == "airebo":
            shutil.copyfile(self.potential, directory / "CH.airebo")
        else:
            for file in ("CH.rebo", INTERLAYER[self.field][1]):
                source = self.potential.with_name(file)
                if hashlib.sha256(source.read_bytes()).hexdigest() != CHECKSUMS[file]:
                    raise ValueError(f"Mismatch in {file}")
                shutil.copyfile(source, directory / file)
        (directory / "in.lmp").write_text(script)
        proc = subprocess.run(
            [str(self.binary), "-in", "in.lmp", "-log", "none", "-nocite"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        if proc.returncode != 0 or "ERROR" in proc.stdout or "ERROR" in proc.stderr:
            raise RuntimeError(
                f"LAMMPS failed ({proc.returncode})\n{proc.stdout[-1400:]}{proc.stderr[-500:]}"
            )
        return proc.stdout


def write_data(directory: Path, parts: tuple[Atoms, Atoms], field="airebo"):
    """Use nonperiodic boundaries. Leave room to separate walls along z for an energy zero."""
    size = sum(map(len, parts))
    extent = max(np.linalg.norm(p.xyz, axis=1).max() for p in parts)
    if not np.isfinite(extent) or extent > 240:
        raise ValueError("Invalid coordinates")
    radius = int(extent) + 10
    with (directory / "bearing.data").open("w") as f:
        print("Nanollm bearing\n", file=f)
        print(f"{size} atoms\n2 atom types\n", file=f)
        print(
            f"{-radius} {radius} xlo xhi\n{-radius} {radius} ylo yhi\n{-radius} {radius * 3 + 12} zlo zhi",
            file=f,
        )
        style = "atomic" if field == "airebo" else "full"
        print(f"\nMasses\n\n1 12.011\n2 1.008\n\nAtoms # {style}\n", file=f)
        i = 0
        for layer, part in enumerate(parts, 1):
            if not np.isin(part.numbers, [1, 6]).all():
                raise ValueError("AIREBO data must be C and H")
            for number, (x, y, z) in zip(part.numbers, part.xyz, strict=True):
                i += 1
                kind = 1 if number == 6 else 2
                fields = str(kind) if field == "airebo" else f"{layer} {kind} 0"
                print(f"{i} {fields} {x:.13f} {y:.13f} {z:.13f}", file=f)
    return 2 * radius + 11


def initialization(nshaft: int, field="airebo") -> str:
    if field == "airebo":
        style, pair = "atomic", "pair_style airebo 3.0 1 1\npair_coeff * * CH.airebo C H"
    else:
        name, filename = INTERLAYER[field]
        style = "full"
        pair = (
            f"pair_style hybrid/overlay rebo {name} 16.0 1\n"
            "pair_coeff * * rebo CH.rebo C H\n"
            f"pair_coeff * * {name} {filename} C H"
        )
    return f"""units metal
atom_style {style}
boundary f f f
read_data bearing.data
group shaft id 1:{nshaft}
group sleeve subtract all shaft
{pair}
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
"""


def scan_script(
    nshaft: int, symmetry: int, separation: float, samples: int, probes, field="airebo"
) -> str:
    """Rigid energy/force/torque scan over one shaft period. No time integration."""
    script = (
        initialization(nshaft, field)
        + """timestep 0.001
variable radialX equal fcm(shaft,x)
variable radialY equal fcm(shaft,y)
variable axial equal fcm(shaft,z)
variable twist equal torque(shaft,z)
thermo 1
thermo_style custom step pe v_radialX v_radialY v_axial v_twist
thermo_modify norm no format float %.16g
"""
    )
    previous = np.zeros(3)
    for probe in probes:
        x, y, _ = probe
        dx, dy, dz = np.array(probe) - previous
        script += f"""displace_atoms shaft move {dx:.15g} {dy:.15g} {dz:.15g} units box
fix drive shaft move rotate {x:.15g} {y:.15g} 0 0 0 1 {samples * symmetry * 0.001:.15g} units box
run {samples} post no
unfix drive
"""
        previous = np.array(probe)
    return (
        script
        + f"""displace_atoms shaft move 0 0 {separation:.15g} units box
run 0 post no
"""
    )


def tables(stdout: str) -> list[np.ndarray]:
    result = []
    active = False
    rows = []
    for line in stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "Step":
            active = True
            rows = []
        elif active and fields and fields[0].isdigit():
            rows.append(list(map(float, fields)))
        elif active and rows:
            result.append(np.asarray(rows))
            active = False
    if not result or not all(np.isfinite(t).all() for t in result):
        raise ValueError("Invalid thermo output")
    return result


def scan_parts(sim: Simulator, parts, symmetry: int, samples=SAMPLES, probes=PROBES):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        separation = write_data(root, parts, sim.field)
        output = sim.run(
            root, scan_script(len(parts[0]), symmetry, separation, samples, probes, sim.field)
        )
    runs = tables(output)
    if (
        len(runs) != len(probes) + 1
        or runs[-1].shape != (1, 6)
        or any(t.shape != (samples + 1, 6) for t in runs[:-1])
    ):
        raise ValueError("Incomplete scan")
    data = np.stack(runs[:-1])[:, :, 1:]
    # Rotating through a whole symmetry period must recover the starting state.
    if not np.allclose(data[:, 0], data[:, -1], rtol=0, atol=1e-6):
        raise ValueError(f"Period did not close: {np.max(np.abs(data[:, 0] - data[:, -1]))}")
    data[:, :, 0] -= runs[-1][0, 1]
    return data[:, :-1, :]


def scan(sim: Simulator, bearing: Bearing, samples=SAMPLES, probes=PROBES):
    return scan_parts(sim, bearing.parts(), bearing.shaft.n, samples, probes)
