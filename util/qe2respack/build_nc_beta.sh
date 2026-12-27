#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Build the standalone QE postprocessor with a CMake-installed, static
# Quantum ESPRESSO and GNU-compatible linker. Use matching MPI and BLAS.
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 QE_INSTALL_PREFIX OUTPUT [extra compiler or linker flags...]" >&2
    exit 2
fi
qe=$1
out=$2
shift 2
src="$(cd "$(dirname "$0")" && pwd)/qe_nc_beta.f90"
lib="$qe/lib"
if [[ ${1:-} == --test ]]; then
    src="$(dirname "$src")/../../local-tools/check_nc_beta.f90"
    shift
fi
[[ -s $lib/libqe_pw.a && -d $qe/include/qe && -s $src ]] || {
    echo 'Expected QE module files in include/qe and static libraries in lib' >&2
    exit 1
}
includes=("-I$qe/include/qe")
for d in "$qe"/include/qe/*; do
    if [[ -d $d ]]; then includes+=("-I$d"); fi
done
# Link the PW/PP subset. Other QE executables can define conflicting
# external Fortran symbols, especially in LTO builds.
archives=()
for a in pw modules pp upflib fftx xclib device_lapack dftd3 modules_c xml fftx_c \
         kssolver_davidson kssolver_cg kssolver_paro kssolver_rmmdiis \
         kssolver_dense kssolver_direct libbeef lax devxlib utilx utilx_c; do
    if [[ -s $lib/libqe_$a.a ]]; then archives+=("$lib/libqe_$a.a"); fi
done
for a in mbd scalapack openblas fftw3_omp fftw3; do
    if [[ -s $lib/lib$a.a ]]; then archives+=("$lib/lib$a.a"); fi
done
"${MPIFC:-mpifort}" -O2 -fopenmp "${includes[@]}" "$src" -o "$out" \
    -Wl,--start-group "${archives[@]}" "$@" -Wl,--end-group -lpthread -ldl -lm
