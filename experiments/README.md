# Section 5 experiments

[RUNS.tsv](RUNS.tsv) gives one solver command per parameter combination, relative to the repository root. The original host column records provenance. Commands execute on the current host. They do not connect to a server.

## Setup

Use a clean Git checkout on an allocated Linux compute host. Activate an environment with NGSolve and Netgen, NumPy, SciPy, PyAMG and Matplotlib. The native kernels need a C++17 compiler, Python development headers and the headers and libraries of the active NGSolve build. Set `FSI_NGSOLVE_INCLUDE` and `FSI_NGSOLVE_LIB` if these are outside the locations used by [build_ngmerge.py](../core/build_ngmerge.py).

From the repository root, choose a fresh output directory and build the shared libraries once per environment.

```bash
export FSI_WORK="$HOME/fsi-paper-runs"
export FSI_PYTHON="$(command -v python3)"
"$FSI_PYTHON" core/build_native.py
"$FSI_PYTHON" core/build_ngmerge.py
"$FSI_PYTHON" core/build_native_p1.py
```

Use a separate allocation for each active solve. Examples 1(a) and 1(b) default to eight threads, configurable with `FSI_NUM_THREADS`. The propeller launchers retain the original CPU assignments for ws7 and ws8 in [propeller.sh](../scripts/propeller.sh). The fixed-mesh time study uses 16 threads. Keep each comparison on the same generated mesh. Numerical outputs remain under `FSI_WORK`.

## 1(a) · Prescribed rotation

Select `sphere`, `cylinder` or `embedded`. Generate the four levels once per geometry and run the rigid-rotation check before solving. For example, for the spherical interface use

```bash
case_dir=experiments/example_1a
bash "$case_dir/run.sh" sphere mesh
bash "$case_dir/run.sh" sphere check
bash "$case_dir/run.sh" sphere solve 2 1000
```

Here the arguments are the level and total number of steps. The rotation rate is π, viscosity is 0.01 and final time is 1.25. Use 1000 steps on levels 1–4 for space and 125, 250, 500, 1000 and 2000 steps on level 2 for time. Then use `bash experiments/example_1a/run.sh sphere pairs`. Reference mesh hashes are in [reference/](example_1a/reference/).

## 1(b) · Fully coupled ellipsoid

```bash
bash experiments/example_1b/run.sh mesh
bash experiments/example_1b/run.sh solve 3 16384
```

The arguments are the level and inverse time step. At final time 1/4 the example above takes 4096 steps. The sine perturbation, interpolated boundary data, quadratic geometry and zero penalty are explicit in [solve.py](example_1b/solve.py). Viscosity is 0.1. Two independent initial meshes give levels 1 → 3 → 5 and 2 → 4, with 1261, 3530, 10088, 28240 and 80704 tetrahedra in level order. See the [selected initial parameters](example_1b/mothers.json) and [reference hashes](example_1b/mesh.sha256).

Use inverse step 16384 for all five levels. For time, use level 3 and inverse steps 1024, 2048, 4096, 8192 and 16384, then `bash experiments/example_1b/run.sh pairs`. The inner velocity is pulled back with its components in body coordinates. Both Example 1 studies use the broken H¹ velocity norm and remove one global mean from the pressure difference.

## 2 and 4 · Fixed-axis propellers

Run these commands for Example 2 on ws7. For Example 4 on ws8, change `example_2` to `example_4`. The check compares interface areas and tests skew-symmetry at three angles.

```bash
case_dir=experiments/example_2
bash "$case_dir/run.sh" mesh
bash "$case_dir/run.sh" check
bash "$case_dir/run.sh" solve
```

Example 2 uses viscosity 0.01 and solid density 6200. It takes 80 steps of 0.025 up to release at time 2 and 100 steps of 0.02 to time 4. Example 4 uses viscosity 0.001, a parabolic inlet and a natural outlet, with 400 steps of 0.025 to time 10. Both use the [same solver](../core/fixed_axis/solve.py).

## 3 · Fixed-point propeller

Use viscosity 0.01 and solid density 10000 throughout. The driven phase ends at time 2. Both studies use [RO2.msh](example_3/RO2.msh).

### Trajectories through time 20

```bash
bash experiments/example_3/run.sh S1 mesh
bash experiments/example_3/run.sh S1 solve
```

The driver takes 800 steps of 0.025. Use `resume` in place of `solve` to continue an interrupted propeller trajectory with the same code. The following counts refer to the original generated meshes.

| Case | Host | Radius | Mesh input h | Tetrahedra |
|---|---|---:|---:|---:|
| S1 | ws7 | 0.12 | 0.0090 | 113153 |
| S2 | ws8 | 0.13 | 0.0090 | 112902 |
| S3 | ws8 | 0.12 | 0.0100 | 97362 |
| S4 | ws7 | 0.12 | 0.0135 | 76610 |

### Fig. 5.12, right · Temporal differences at time 4

```bash
case_dir=experiments/example_3/temporal
bash "$case_dir/run.sh" mesh
for dt in 0.1 0.05 0.025 0.0125 0.00625 0.003125; do
    bash "$case_dir/run.sh" solve "$dt"
done
bash "$case_dir/run.sh" pairs
```

[mesh.py](example_3/temporal/mesh.py) constructs an independent straight-sided mesh with radius 0.12 and input h = 0.007. The original combined.vol SHA-256 is `da0db4500dbe012e2afed09219147a9773532258d32fdd6501731aecc2315830`. Generated mesh hashes can depend on the Netgen environment.

[solve.py](example_3/temporal/solve.py) supplies the same mesh and checkpoint callbacks to [powered.py](example_3/temporal/powered.py) and [free.py](example_3/temporal/free.py). Run both phases through the launcher. The inertia is continuous across release. [pairs.py](example_3/temporal/pairs.py) checks mesh identity and compares successive terminal states. It uses L² velocity differences in laboratory components on the ALE reference mesh, pressure modulo a global constant, angular velocity, orientation and torque from the discrete angular momentum balance.
