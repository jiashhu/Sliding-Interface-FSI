set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
py="$HOME/ex1-ws8-direct-1128/run-python"
if ! test -x "$py"; then
  py="$HOME/.venvs/fsi3d-upper-mg-20261121/bin/python"
  export LD_LIBRARY_PATH="$HOME/miniconda3/envs/ngsolve/lib"
fi
