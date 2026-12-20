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
if test "$mode" = release; then flock -w 5400 9; else flock -n 9; fi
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
elif test "$mode" = resume || test "$mode" = release; then
 cd BE1
 sha256sum -c lib.sha256 >/dev/null
 env | grep -E '^(FSI_|OPENBLAS_NUM_|MKL_|OMP_|EX3_CASE=)' | sort | cmp - settings
 test -s state.json
 test ! -e "result$N.json"
 if test "$mode" = release; then
  test "$(cat source.commit)" = 1bf12f675b6824a941265dd63530641f96ff60c2
  test "$rev" != "$(cat source.commit)"
  cmp state.json fields/step0080.json
  test -s fields/step0080.npz
  test ! -e fields/step0081.npz
  test ! -e free.commit
  test -s check81.json
  cp -n check81.json check81.before-mask-fix.json
  echo "$rev" > free.commit
 elif test -s free.commit; then
  test "$rev" = "$(cat free.commit)"
 else
  test "$rev" = "$(cat source.commit)"
 fi
else exit 1
fi
echo "$(date -Is) $host $PWD $mode bash $src/run.sh $EX3_CASE $mode $N taskset -c $cores $py -u $src/solve.py $N" >> launches
trap 'rc=$?; echo "$(date -Is) status $rc" >> launches; if [ "$rc" -ne 0 ]; then echo "Failed ($rc)" >&2; fi' EXIT
taskset -c "$cores" "$py" -u "$src/solve.py" "$N" >>run.log 2>&1
test -s "result$N.json"
