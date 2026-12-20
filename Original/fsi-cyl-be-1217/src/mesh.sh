#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$root/mesh"
exec 9>mesh.lock
flock -n 9
test ! -e mesh.json
echo "host=$host root=$root/mesh cpus=$cores"
git -C "$src" rev-parse HEAD > source.commit
date -Is > started
echo "taskset -c $cores $py -u $src/make_mesh.py" > command
taskset -c "$cores" "$py" -u "$src/make_mesh.py"
date -Is > completed
