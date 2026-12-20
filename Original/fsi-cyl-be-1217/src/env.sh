set -eu
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lib="$HOME/ex1-three-p2-1214"
source "$lib/env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src:$lib/package:$lib"
export FSI_NUM_THREADS=64 FSI_NATIVE_THREADS=64 FSI_LINEAR_SOLVER=upper-amg
export FSI_UPPER_SIDE=right FSI_UPPER_VELOCITY_BACKEND=native-p1-skew FSI_P1_MATRIX_BACKEND=csr
export FSI_UPPER_FALLBACK=0 FSI_UPPER_VELOCITY_CYCLES=1 FSI_UPPER_PRESSURE_CYCLES=1
export FSI_SOLVER_RTOL=1e-12 FSI_UPPER_RESTART=160 FSI_UPPER_MAX_ITERATIONS=800 FSI_UPPER_MAX_SECONDS=1800
export FSI_CYLINDER_OVERLAY=native FSI_MERGE_BACKEND=native FSI_SOLVER_VERBOSE=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export PAPER_CASE=$1
host=$(hostname -s)
case "$host:$PAPER_CASE" in
 ws7:2) cores=64-127;;
 ws8:4) cores=0-63;;
 *) exit 3;;
esac
test "$USER" = jiashhu
root="$HOME/fsi-cyl-be-1217/runs/cylinder_be_1217/ex$PAPER_CASE-$host"
