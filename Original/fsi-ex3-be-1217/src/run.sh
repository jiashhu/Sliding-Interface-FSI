#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode=${2:-new}
N=${3:-160}
[[ "$N" =~ ^[0-9]+$ ]] && test "$N" -ge 160 || exit 4
case "$EX3_CASE" in
 S1|S2) h=0.0090;;
 S3) h=0.0100;;
 S4) h=0.0135;;
esac
cd "$root"
exec 9>>production.lock
flock -n 9
git -C "$src" diff --quiet HEAD
rev=$(git -C "$src" rev-parse HEAD)
test -s "mesh-$h/mesh.json"
if test "$mode" = new; then
 mkdir BE1
 cd BE1
 mkdir mesh
 cp "../mesh-$h"/{mesh.json,reference.vol,command} mesh/
 echo "$rev" > source.commit
 sha256sum "$lib"/package/*.py "$lib"/package/native/*.{cpp,hpp} "$lib"/env.sh > lib.sha256
 env | grep -E '^(FSI_|OPENBLAS_NUM_|MKL_|OMP_|EX3_CASE=)' | sort > settings
elif test "$mode" = resume; then
 cd BE1
 test "$rev" = "$(cat source.commit)"
 sha256sum -c lib.sha256 >/dev/null
 env | grep -E '^(FSI_|OPENBLAS_NUM_|MKL_|OMP_|EX3_CASE=)' | sort | cmp - settings
 test -s state.json
 test ! -e "result$N.json"
else exit 1
fi
echo "$(date -Is) $host $PWD $mode bash $src/run.sh $EX3_CASE $mode $N taskset -c $cores $py -u $src/solve.py $N" >> launches
trap 'rc=$?; echo "$(date -Is) status $rc" >> launches; if [ "$rc" -ne 0 ]; then echo "Failed ($rc)" >&2; fi' EXIT
taskset -c "$cores" "$py" -u "$src/solve.py" "$N" >>run.log 2>&1
test -s "result$N.json"
