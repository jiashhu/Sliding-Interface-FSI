set -eu
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lib="$HOME/ex1-three-p2-1214"
source "$lib/env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src:$lib/package" EX3_CASE=$1
export FSI_NUM_THREADS=32 FSI_NATIVE_THREADS=32 FSI_LINEAR_SOLVER=upper-amg
export FSI_UPPER_SIDE=right FSI_UPPER_VELOCITY_BACKEND=native-p1-skew FSI_P1_MATRIX_BACKEND=csr
export FSI_UPPER_FALLBACK=0 FSI_UPPER_VELOCITY_CYCLES=1 FSI_UPPER_PRESSURE_CYCLES=1
export FSI_SOLVER_RTOL=1e-12 FSI_UPPER_RESTART=160 FSI_UPPER_MAX_ITERATIONS=800 FSI_UPPER_MAX_SECONDS=1800
export FSI_MERGE_BACKEND=native FSI_SOLVER_VERBOSE=1 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
host=$(hostname -s)
case "$host:$EX3_CASE" in
 ws7:S1) cores=0-31;;
 ws7:S4) cores=32-63;;
 ws8:S2) cores=64-95;;
 ws8:S3) cores=96-127;;
 *) exit 3;;
esac
test "$USER" = jiashhu
root="$HOME/fsi-ex3-be-1217/runs/ex3_be_1217/$EX3_CASE-$host"
test -x "$py"
