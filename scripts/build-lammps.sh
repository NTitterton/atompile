#!/bin/sh
# Build the simulator out of tree, inside the project's ignored directory.
set -eu
src=${1:-lammps-stable_22Jul2025_update3}
build=.local/build/lammps
cmake -S "$src/cmake" -B "$build" -D BUILD_MPI=off -D BUILD_OMP=off \
    -D PKG_MANYBODY=on -D PKG_MOLECULE=on -D PKG_RIGID=on -D PKG_INTERLAYER=on \
    -D CMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel "${JOBS:-4}"
"$build/lmp" -h | grep -Ei 'airebo|ilp/graphene/hbn|kolmogorov/crespi/full'
