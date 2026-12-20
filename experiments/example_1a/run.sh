#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$src/../.." && pwd -P)
source "$repo/scripts/environment.sh"
case "${1:-}" in
    sphere)   mesh_args=(2.7 .65 4 .36 .65);;
    cylinder) mesh_args=(2.7 .65 4 .36);;
    embedded) mesh_args=(2.3 .8 4 .32);;
    *) echo 'Choose sphere, cylinder or embedded' >&2; exit 2;;
esac
export EX1_INTERFACE=$1
start_case "example_1a/$1"
case "${2:-}" in
    mesh)
        test ! -e meshes
        "$py" -u "$src/mesh.py" "${mesh_args[@]}"
        sha256sum meshes/*.vol > mesh.sha256
        ;;
    check)
        sha256sum -c mesh.sha256
        FSI_NUM_THREADS=4 FSI_NATIVE_THREADS=4 "$py" -u "$src/rigid_test.py"
        touch patch.ok
        ;;
    solve)
        test -e patch.ok
        sha256sum -c mesh.sha256
        "$py" -u "$src/solve.py" --directory results --level "$3" --steps "$4"
        ;;
    pairs) "$py" -u "$src/pairs.py";;
    *) echo 'Choose mesh, check, solve LEVEL STEPS or pairs' >&2; exit 2;;
esac
