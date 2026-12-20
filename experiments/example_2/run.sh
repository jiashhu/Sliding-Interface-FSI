#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$src/../.." && pwd -P)
source "$repo/scripts/environment.sh"
export PAPER_CASE=2
source "$repo/scripts/propeller.sh"
