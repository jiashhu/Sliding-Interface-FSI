#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$root/$2"
echo "host=$host root=$PWD threads=64"
git -C "$src" rev-parse HEAD > source.commit
date -Is > started
echo "taskset -c $cores $py -u $src/model.py" > command
taskset -c "$cores" "$py" -u "$src/model.py"
date -Is > completed
