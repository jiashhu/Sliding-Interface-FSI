# Common launch protocol for Examples 2, 3 (S1-S4) and 4.
host=$(hostname -s)
driver=$repo/core/fixed_axis
subdir=example_$PAPER_CASE
threads=64
case "$host:$PAPER_CASE:${EX3_CASE:-}" in
    ws7:2:*) cores=64-127;;
    ws8:4:*) cores=0-63;;
    ws7:3:S1) cores=0-31;;
    ws7:3:S4) cores=32-63;;
    ws8:3:S2) cores=64-95;;
    ws8:3:S3) cores=96-127;;
    *) echo "No CPU assignment for this case on $host" >&2; exit 3;;
esac
if [[ $PAPER_CASE == 3 ]]; then
    threads=32
    subdir="$subdir/$EX3_CASE"
    driver=$src
fi
export FSI_NUM_THREADS=$threads FSI_NATIVE_THREADS=$threads
export FSI_UPPER_RESTART=160 FSI_UPPER_MAX_SECONDS=1800 FSI_SOLVER_VERBOSE=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE CHECK_DIR=check
start_case "$subdir"
exec 9>>production.lock
flock -n 9
command_py=(taskset -c "$cores" "$py" -u)
case "${1:-}" in
    mesh)
        mkdir mesh
        cd mesh
        "${command_py[@]}" "$driver/mesh.py"
        touch completed
        ;;
    check)
        test "$PAPER_CASE" != 3
        mkdir check
        cd check
        "${command_py[@]}" "$driver/model.py"
        ;;
    solve|resume)
        test -e mesh/completed
        args=()
        if [[ $PAPER_CASE == 3 ]]; then
            args=(800)
        else
            test -s check/verified.json
        fi
        if [[ $1 == solve ]]; then
            mkdir BE1
            cd BE1
            if [[ $PAPER_CASE == 3 ]]; then ln -s ../mesh mesh; fi
            git -C "$repo" rev-parse HEAD > source.commit
            sha256sum "$repo"/core/*.py "$repo"/core/native/*.{cpp,hpp} "$driver"/*.py "$src"/*.py > lib.sha256
            printf '%s\n' "$host" "$cores" "$threads" "$FSI_SOLVER_RTOL" "$FSI_UPPER_RESTART" > settings
        else
            cd BE1
            test -s state.json
            test "$(git -C "$repo" rev-parse HEAD)" = "$(cat source.commit)"
            sha256sum -c lib.sha256 >/dev/null
        fi
        "${command_py[@]}" "$driver/solve.py" "${args[@]}"
        ;;
    *) echo 'Choose mesh, check (2 and 4 only), solve or resume' >&2; exit 2;;
esac
