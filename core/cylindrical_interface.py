"""Cylindrical P2/P1 coupling with explicit normals and reusable CSR slots."""
from time import perf_counter

import numpy as np

from native_interface import NativeInterfacePlan
from spherical_overlay import OverlayQuadrature


class CappedCylinderAssembly:
    """Assemble a fitted side and optional two end caps in one persistent graph.

    Tetrahedron tables are indexed by interface face, in the same order as
    CylinderOverlay. Each row stores the actual adjacent volume tetrahedron
    (a tetrahedron may own more than one face). The basis is extended in
    ambient coordinates at all physical quadrature points.
    """
    def __init__(self, outer_side, radius, z_bounds, outer_caps=None, order=8):
        from cylindrical_overlay import CylinderOverlay
        self.overlay = CylinderOverlay(outer_side, radius, z_bounds, outer_caps, order)
        self.plan = NativeInterfacePlan()

    def assemble(self, inner_side, inner_caps, inner_coefficients, outer_coefficients,
                 inner_velocity_dofs, outer_velocity_dofs, inner_pressure_dofs,
                 outer_pressure_dofs, velocity, viscosity, h, total, *, penalty=0.,
                 threads=None):
        start = perf_counter()
        q = self.overlay.quadrature(inner_side, inner_caps, threads=threads)
        geometry_done = perf_counter()
        matrix = self.plan.assemble(q, inner_coefficients, outer_coefficients,
            inner_velocity_dofs, outer_velocity_dofs, inner_pressure_dofs,
            outer_pressure_dofs, velocity, self.overlay.radius, viscosity, h, total,
            penalty=penalty, normals=q.normals, threads=threads)
        matrix.fsi_assembly_stats.update(geometry_seconds=geometry_done-start,
            cap_preparation_seconds=self.overlay.cap_preparation_seconds,
            cap_overlay_seconds=list(self.overlay.cap_overlay_seconds),
            interface_seconds=perf_counter()-start)
        return matrix, q
