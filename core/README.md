# Core numerical implementation

An example supplies the domain, boundary conditions, physical parameters and time loop. The drivers select the following common components.

| Operation | Source |
|---|---|
| P2 geometry, deformation and inverse-map coefficients | [isoparametric.py](isoparametric.py) |
| NGSolve velocity, pressure, convection and mean constraint | [volume_blocks.py](volume_blocks.py) |
| Identify adjacent tetrahedra and local degrees of freedom | [trace_mesh.py](trace_mesh.py) |
| Assemble paired interface traces | [surface.py](surface.py) · [native_interface.py](native_interface.py) |
| Spherical intersection and quadrature | [spherical_overlay.py](spherical_overlay.py) · [overlay_kernel.cpp](native/overlay_kernel.cpp) |
| Cylindrical side and circular end faces | [cylindrical_overlay.py](cylindrical_overlay.py) · [cylinder_side.cpp](native/cylinder_side.cpp) · [cylinder_cap.cpp](native/cylinder_cap.cpp) |
| Basis evaluation, local inverse and sparse assembly | [interface_kernel.cpp](native/interface_kernel.cpp) · [interface_sparse.cpp](native/interface_sparse.cpp) |
| Combine blocks, couple rigid motion and solve | [performance.py](performance.py) · [upper_amg_solver.py](upper_amg_solver.py) |
| Examples 2 and 4 | [Mesh](fixed_axis/mesh.py) · [Spaces and checks](fixed_axis/model.py) · [Time loop](fixed_axis/solve.py) |

## Differences between the experiments

- Example 1(a), Examples 2 and 4, and the long runs in Example 3 call `Surface`. Example 1(b) calls `SphereOverlay` and `NativeInterfacePlan` directly. They all use the same native assembly kernels.
- Spherical quadrature uses seven points per Duffy coordinate for Example 1(a) and S1–S4 in Example 3. The remaining spherical and cylindrical rules use six points per coordinate. All paper runs use zero jump penalty.
- [The time study in Example 3](../experiments/example_3/temporal/) uses a fixed straight-sided mesh and [affine trace assembly](spherical_interface_assembly.py). It uses the default NGSolve volume rule. Example 1(b) requests four extra orders and assembles the forcing separately. Other quadratic drivers request three extra orders and six for the source term.
- Example 4 includes the outlet contribution and leaves the pressure mean free. The other cases impose one global pressure constraint.
