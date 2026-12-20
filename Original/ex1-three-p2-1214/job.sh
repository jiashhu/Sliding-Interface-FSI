#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export EX1_INTERFACE=$1
shift
cd "$EX1_INTERFACE"
test -e mesh.ok
test -e patch.ok
sha256sum -c --ignore-missing hash.txt
c=$1; count=$2; shift 2
export FSI_NUM_THREADS=$count FSI_NATIVE_THREADS=$count FSI_LINEAR_SOLVER=upper-amg
export FSI_UPPER_SIDE=right FSI_UPPER_VELOCITY_BACKEND=native-p1-skew FSI_P1_MATRIX_BACKEND=csr
export FSI_UPPER_FALLBACK=0 FSI_UPPER_VELOCITY_CYCLES=1 FSI_UPPER_PRESSURE_CYCLES=1
export FSI_SOLVER_RTOL=1e-12 FSI_UPPER_RESTART=240 FSI_UPPER_MAX_ITERATIONS=800 FSI_UPPER_MAX_SECONDS=1200
export FSI_CYLINDER_OVERLAY=native FSI_MERGE_BACKEND=native
mkdir -p results
for j in "$@"; do
   IFS=: read -r l n stop <<<"$j"
   grep " meshes/L$l.vol$" hash.txt | sha256sum -c -
   log=L${l}_N$n.log
   echo "$(date -Is) $c $j" >> $log
   taskset -c "$c" "$py" -u ../run.py --directory results --level "$l" --steps "$n" ${stop:+--stop-after "$stop"} >>$log 2>&1
done
if [[ "$l" == 2 ]]; then
   taskset -c "$c" "$py" -u ../pairs.py
fi
