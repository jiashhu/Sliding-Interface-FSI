#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export EX1_INTERFACE="$1" PYTHONPATH="$PWD"
shift
mkdir -p "$EX1_INTERFACE"
cd "$EX1_INTERFACE"
test ! -e mesh.ok
"$py" -u ../mesh.py "$@"
if [ "$EX1_INTERFACE" = cylinder ]; then sha256sum -c ../mesh.sha256; fi
sha256sum meshes/*.vol > hash.txt
touch mesh.ok
