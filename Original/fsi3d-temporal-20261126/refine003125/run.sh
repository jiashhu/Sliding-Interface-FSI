#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FSI_UPPER_PRESSURE_CYCLES=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$HOME/miniconda3/envs/ngsolve/lib"
py="$HOME/.venvs/fsi3d-upper-mg-20261121/bin/python"
"$py" -u code/tools/run_paper_propeller.py --mesh mesh --dt .003125 --output dt003125
"$py" -u refine003125/finish_t4.py
