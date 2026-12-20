# Sourced by the per-example launchers on a Linux compute host.
set -euo pipefail
: "${FSI_WORK:?Set FSI_WORK to an absolute directory outside this checkout}"
[[ $FSI_WORK = /* ]] || exit 2
work=$(realpath -m "$FSI_WORK")
case "$work/" in "$repo/"*) echo "Use a separate output directory" >&2; exit 2;; esac
py=${FSI_PYTHON:-python3}
export PYTHONPATH="$src:$repo/core" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export FSI_NUM_THREADS=${FSI_NUM_THREADS:-8}
export FSI_NATIVE_THREADS="$FSI_NUM_THREADS" FSI_LINEAR_SOLVER=upper-amg
export FSI_UPPER_SIDE=right FSI_UPPER_VELOCITY_BACKEND=native-p1-skew FSI_P1_MATRIX_BACKEND=csr
export FSI_UPPER_FALLBACK=0 FSI_UPPER_VELOCITY_CYCLES=1 FSI_UPPER_PRESSURE_CYCLES=1
export FSI_SOLVER_RTOL=1e-12 FSI_UPPER_RESTART=240 FSI_UPPER_MAX_ITERATIONS=800 FSI_UPPER_MAX_SECONDS=1200
export FSI_CYLINDER_OVERLAY=native FSI_MERGE_BACKEND=native FSI_INTERFACE_SPARSE_BACKEND=csr
export FSI_VOLUME_BACKEND=blocks
start_case() {
    export FSI_CASE_DIR="$work/$1"
    mkdir -p "$FSI_CASE_DIR"
    cd "$FSI_CASE_DIR"
    printf 'host=%s output=%s\n' "$(hostname -s)" "$PWD"
}
