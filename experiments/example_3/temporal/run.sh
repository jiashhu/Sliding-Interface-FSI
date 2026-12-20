#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$src/../../.." && pwd -P)
source "$repo/scripts/environment.sh"
export FSI_NUM_THREADS=16 FSI_NATIVE_THREADS=16
start_case example_3/temporal
case "${1:-}" in
    mesh) "$py" -u "$src/mesh.py" --h 0.007 --output mesh;;
    solve|resume)
        case "$2" in
            0.1|0.05|0.025|0.0125|0.00625|0.003125) ;;
            *) echo 'Use a time step from RUNS.tsv' >&2; exit 2;;
        esac
        args=()
        if [[ $1 == resume ]]; then args=(--resume); fi
        "$py" -u "$src/solve.py" --mesh mesh --dt "$2" --output "dt_$2" "${args[@]}"
        ;;
    pairs) "$py" -u "$src/pairs.py";;
    *) echo 'Choose mesh, solve DT, resume DT or pairs' >&2; exit 2;;
esac
