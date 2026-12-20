#!/bin/bash
set -eu
level=$1; series=$2; cores=$3; threads=$4; shift 4
case "$(hostname -s)" in
ws6|ws8) py="$HOME/ex1-ws8-direct-1128/run-python"; pkg="$HOME/ex1-embedded-225-20261208/code/package";;
ws7) py="$HOME/.venvs/fsi3d-upper-mg-20261121/bin/python"; pkg="$HOME/ex1-cylinder-scale-20261201/code/package";;
*) exit 2;;
esac
export PYTHONPATH="$PWD/package:$PWD:$pkg"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export FSI_NUM_THREADS="$threads" FSI_NATIVE_THREADS="$threads" FSI_LINEAR_SOLVER=upper-amg FSI_UPPER_FALLBACK=0 FSI_UPPER_SIDE=right FSI_UPPER_VELOCITY_BACKEND=native-p1-skew FSI_P1_MATRIX_BACKEND=csr FSI_UPPER_VELOCITY_CYCLES=1 FSI_UPPER_PRESSURE_CYCLES=1 FSI_SOLVER_RTOL=1e-10 FSI_UPPER_RESTART=240 FSI_UPPER_MAX_ITERATIONS=800 FSI_UPPER_MAX_SECONDS=1800 FSI_MERGE_BACKEND=native
case "$series" in
paper) n=512; args=();;
paper-half) n=1024; args=();;
sine) n=16384; args=(--sine-quarter);;
*) exit 2;;
esac
exec taskset -c "$cores" "$py" -u solve.py "$level" "$n" --draft-affine --standard-p2 "${args[@]}" "$@"
