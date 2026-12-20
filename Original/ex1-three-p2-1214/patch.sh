set -eu
cd "$(dirname "$0")"
source env.sh
export EX1_INTERFACE=$1 FSI_NUM_THREADS=4 FSI_NATIVE_THREADS=4 FSI_CYLINDER_OVERLAY=native
cd "$1"
"$py" -u ../rigid_test.py > patch.log 2>&1 || { tail -12 patch.log; exit 1; }
cat patch.log
touch patch.ok
