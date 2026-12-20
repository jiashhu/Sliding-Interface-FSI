set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ "$2" =~ ^0\.[0-9]+$ ]]
mkdir -p "$root"
mkdir "$root/mesh-$2"
cd "$root/mesh-$2"
echo "$(date -Is) $host $PWD taskset -c $cores $py -u $src/mesh.py $2" > command
git -C "$src" rev-parse HEAD >> command
exec taskset -c "$cores" "$py" -u "$src/mesh.py" "$2" > mesh.log 2>&1
