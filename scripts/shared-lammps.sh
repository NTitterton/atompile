#!/bin/sh
# Build a second copy of the pinned serial library for in-process force queries.
# Keep the exact executable used by ongoing simulations intact.
set -eu
src=${1:-lammps-stable_22Jul2025_update3}
build=.local/build/force
cmake -S "$src/cmake" -B "$build" -D BUILD_MPI=off -D BUILD_OMP=off \
    -D BUILD_SHARED_LIBS=on -D PKG_MANYBODY=on \
    -D CMAKE_BUILD_TYPE=Release
cmake --build "$build" --target lammps --parallel "${JOBS:-2}"
