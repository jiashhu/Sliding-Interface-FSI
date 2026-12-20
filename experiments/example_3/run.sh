#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$src/../.." && pwd -P)
source "$repo/scripts/environment.sh"
export PAPER_CASE=3 EX3_CASE="${1:?Choose S1 to S4}"
shift
source "$repo/scripts/propeller.sh"
