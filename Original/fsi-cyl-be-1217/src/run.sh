#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$root/$2"
exec 9>"$root/production.lock"
flock -n 9
export CHECK_DIR=check1
test -e "$root/$CHECK_DIR/completed"
test ! -e result.json
trap 'rc=$?; echo "$(date -Is) status $rc" >> launches; if [ "$rc" -ne 0 ]; then echo "Failed ($rc)" >&2; fi' EXIT
echo "$host $PWD $cores"
rev=$(git -C "$src" rev-parse HEAD)
if test -e source.commit; then
 test "$rev" = "$(cat source.commit)"
 sha256sum -c lib.sha256 >/dev/null
else
 echo "$rev" > source.commit
 sha256sum "$lib"/package/*.py "$lib"/package/native/*.{cpp,hpp} "$lib"/env.sh > lib.sha256
fi
echo "$(date -Is) taskset -c $cores $py -u $src/solve.py" >> launches
env | grep -E '^(FSI_|OPENBLAS_NUM_|MKL_|OMP_|PAPER_CASE=|CHECK_DIR=)' | sort > settings
taskset -c "$cores" "$py" -u "$src/solve.py"
test -s result.json
