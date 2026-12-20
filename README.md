# Sliding-Interface FSI

Source code and geometry inputs for *Energy-dissipating ALE sliding-interface FEM for fluid–rigid body interaction with cylindrical and spherical artificial interfaces* by Jiashun Hu, Buyang Li, Jilu Wang and Boyang Yu.

## Where to start

- **[core/](core/)** contains the shared numerical implementation. Start with [NGSolve volume forms](core/volume_blocks.py), [ALE geometry](core/isoparametric.py), [interface assembly](core/surface.py) and [C++ kernels](core/native/).
- **[experiments/](experiments/)** follows Section 5 of the paper. Each example has a `run.sh` entry point. The [run index](experiments/RUNS.tsv) lists the 45 solver configurations.
- **[scripts/](scripts/)** sets up the Linux environment and CPU assignments. Follow the [build and run instructions](experiments/README.md) on the compute host.

| Section 5 | Problem | Parameters and input | Solver |
|---|---|---|---|
| [1(a)](experiments/example_1a/) | Prescribed rotation, three interfaces | [Interfaces](experiments/example_1a/config.py) · [Meshes](experiments/example_1a/mesh.py) | [Manufactured flow](experiments/example_1a/solve.py) |
| [1(b)](experiments/example_1b/) | Fully coupled ellipsoid | [Meshes](experiments/example_1b/mesh.py) · [Boundary projection](experiments/example_1b/geometry.py) | [Exact fields and coupled solve](experiments/example_1b/solve.py) |
| [2](experiments/example_2/) | Fixed-axis propeller | [Configuration](experiments/example_2/config.py) · RO1.msh | [Fixed-axis solver](core/fixed_axis/solve.py) |
| [3](experiments/example_3/) | Fixed-point propeller, S1–S4 | [Configuration](experiments/example_3/config.py) · RO2.msh | [Powered and free rotation](experiments/example_3/solve.py) |
| [3, Fig. 5.12 right](experiments/example_3/temporal/) | Temporal refinement | [Independent fixed mesh](experiments/example_3/temporal/mesh.py) · same RO2.msh | [Six time steps](experiments/example_3/temporal/solve.py) · [Differences and torque](experiments/example_3/temporal/pairs.py) |
| [4](experiments/example_4/) | Propeller with inflow | [Configuration](experiments/example_4/config.py) · ship2.msh | [Fixed-axis solver with outlet](core/fixed_axis/solve.py) |

## Provenance

This checkout consolidates the paper drivers and their shared kernels. The [original run sources](https://github.com/jiashhu/Sliding-Interface-FSI/tree/e7bcd9578d4fb77e327cf7883745937b73b9b8f9/Original), [source index](https://github.com/jiashhu/Sliding-Interface-FSI/blob/e7bcd9578d4fb77e327cf7883745937b73b9b8f9/Original/SOURCES.tsv) and [manuscript cross-check in Chinese](https://github.com/jiashhu/Sliding-Interface-FSI/blob/e7bcd9578d4fb77e327cf7883745937b73b9b8f9/Original/README.md) remain in Git history. Use that commit for a byte-for-byte audit. The reorganized entry points have undergone static checks only. Numerical equivalence has not been tested.

The inputs include the three propeller geometries. Generated fluid meshes, fields, checkpoints, logs, plots and binary libraries stay on the compute hosts.
