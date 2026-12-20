# Sliding-Interface FSI

Source code and geometry inputs for *Energy-dissipating ALE sliding-interface FEM for fluid–rigid body interaction with cylindrical and spherical artificial interfaces* by Jiashun Hu, Buyang Li, Jilu Wang and Boyang Yu.

This private repository accompanies the numerical experiments in Section 5. The [run index](Original/RUNS.tsv) lists 45 parameter combinations. The [manuscript and code comparison (中文)](Original/README.md) identifies the source versions, mesh sizes, quadrature orders and error definitions.

## Numerical examples

| Example | Figures | Entry points | Main settings |
|---|---|---|---|
| 1(a) · Prescribed rotation | 5.1 | [Driver](Original/ex1-three-p2-1214/run.py) · [Interfaces](Original/ex1-three-p2-1214/config.py) · [Time differences](Original/ex1-three-p2-1214/pairs.py) | Sphere, cylinder and embedded cylinder. Four spatial levels, final time 1.25. |
| 1(b) · Fully coupled ellipsoid | 5.2 | [Manufactured solution and solver](Original/ellipsoid-global-p2-1211/solve.py) · [Meshes](Original/ellipsoid-global-p2-1211/build.py) · [Parameters](Original/ellipsoid-global-p2-1211/submission_parameters.json) | Spherical interface. Five meshes from two initial meshes, final time 0.25. |
| 2 · Fixed-axis propeller | 5.3–5.7 | [Case selection](Original/fsi-cyl-be-1217/src/config.py) · [Solver](Original/fsi-cyl-be-1217/src/solve.py) | `PAPER_CASE=2`. Release at 2, final time 4. |
| 3 · Fixed-point propeller | 5.8–5.11 and 5.12 left and center | [S1–S4](Original/fsi-ex3-be-1217/src/config.py) · [Powered phase](Original/fsi-ex3-be-1217/src/solve.py) · [Free phase](Original/fsi-ex3-be-1217/free1/solve.py) | Release at 2, step size 0.025. The figures use the trajectory through time 20. |
| 3 · Temporal refinement | 5.12 right | [Parameterized driver](Original/fsi3d-temporal-20261126/code/tools/run_paper_propeller.py) · [Fixed-step driver for 0.025](Original/FSI3D-paper-propeller-20261122/tools/run_paper_propeller.py) · [Torque](Original/fsi3d-temporal-20261126/torque_1218/extract.py) | Separate fixed mesh. Six step sizes from 0.1 to 0.003125, final time 4. |
| 4 · Propeller with inflow | 5.13–5.15 | [Case selection](Original/fsi-cyl-be-1217/src/config.py) · [Solver and outlet term](Original/fsi-cyl-be-1217/src/solve.py) | `PAPER_CASE=4`. Step size 0.025, final time 10. |

For Example 3 temporal refinement, start with the driver. Its `RunAST` class removes the legacy inertia rescaling and sets the jump penalty to zero before executing the historical templates.

## Implementation

- [NGSolve volume assembly](Original/ex1-three-p2-1214/package/volume_blocks.py) and [Python interface assembly](Original/ex1-three-p2-1214/surface.py).
- [C++ interface kernels](Original/ex1-three-p2-1214/package/native/) for spherical intersections, cylindrical sides, end faces and matrix assembly.
- [Isoparametric geometry](Original/ex1-three-p2-1214/geometry.py) and [mesh generation](Original/ex1-three-p2-1214/mesh.py) for Example 1(a).
- Original Gmsh inputs for [Example 2](Original/fsi-cyl-be-1217/src/RO1.msh), [Example 3](Original/fsi-ex3-be-1217/src/RO2.msh) and [Example 4](Original/fsi-cyl-be-1217/src/ship2.msh). Copies of the Example 3 geometry are included at the paths used by the different drivers.

## Environment and scope

The original Linux jobs use Python, NGSolve/Netgen, NumPy, SciPy and native C++17 kernels. The [source index](Original/SOURCES.tsv) distinguishes the historical versions. Keep the separate package directories in place when inspecting a run.

The launch scripts retain the original host checks, paths, CPU assignments and restart assumptions. Some postprocessing scripts access remote servers. Review these settings before running any script on an authorized compute host. Generated fluid meshes, solution fields, checkpoints, logs, plots and installed environments are excluded.

## File integrity

The contents of [Original](Original/) preserve the supplied archive paths and bytes. To verify the files on Linux without starting a solver, run

```sh
cd Original
sha256sum -c SHA256SUMS
```
