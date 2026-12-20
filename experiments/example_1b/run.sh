#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$src/../.." && pwd -P)
source "$repo/scripts/environment.sh"
export FSI_SOLVER_RTOL=1e-10 FSI_UPPER_MAX_SECONDS=1800
start_case example_1b
case "${1:-}" in
    mesh)
        test ! -e meshes
        "$py" -u "$src/mesh.py"
        sha256sum meshes/*.vol > mesh.sha256
        ;;
    solve) sha256sum -c mesh.sha256; "$py" -u "$src/solve.py" "$2" "$3";;
    pairs) "$py" -u "$src/pairs.py";;
    *) echo 'Choose mesh, solve LEVEL INVERSE_STEP or pairs' >&2; exit 2;;
esac
