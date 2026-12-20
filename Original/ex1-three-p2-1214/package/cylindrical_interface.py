"""Cylindrical P2/P1 coupling with explicit normals and reusable CSR slots."""
from time import perf_counter

import numpy as np

from native_interface import NativeInterfacePlan
from spherical_overlay import OverlayQuadrature


class LayeredCylinderAssembly:
    """Port the historical layered-cylinder quadrature without changing points.

    The eight slots are the reference cell's two rotating tetrahedra and
    their six outer neighbors. The original code reuses their local basis
    tables by rotation and axial translation. Here those rigid maps are
    applied to the affine barycentric coefficients in one vectorized batch.
    """
    pairs = ((0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (4, 7))
    inner_slots = (0, 4)
    outer_slots = (1, 2, 3, 5, 6, 7)

    def __init__(self, sectors, layers, sector_angle, layer_height, pressure_offset,
                 total, threads):
        self.size = sectors * layers
        self.pressure_offset = pressure_offset
        self.total = total
        self.threads = threads
        self.plan = NativeInterfacePlan()
        angles = sector_angle * np.tile(np.arange(sectors), layers)
        self.cos = np.cos(angles)
        self.sin = np.sin(angles)
        self.dz = layer_height * np.repeat(np.arange(layers), sectors)
        self.inverse_map = np.broadcast_to(np.eye(4), (self.size, 4, 4)).copy()
        self.inverse_map[:, 0, 0] = self.inverse_map[:, 1, 1] = self.cos
        self.inverse_map[:, 0, 1] = -self.sin
        self.inverse_map[:, 1, 0] = self.sin
        self.inverse_map[:, 3, 2] = -self.dz

    def assemble(self, nodes, weights, tetrahedra, velocity_dofs, pressure_dofs,
                 velocity, radius, viscosity, h):
        reference = np.linalg.inv(np.concatenate(
            (np.asarray(tetrahedra), np.ones((8, 4, 1))), axis=2))
        coefficients = self.inverse_map[None] @ reference[:, None]
        vi = np.asarray(velocity_dofs, dtype=np.int64).transpose(1, 0, 2)
        pi = np.asarray(pressure_dofs, dtype=np.int64).transpose(1, 0, 2)
        if vi.shape != (8, self.size, 30) or pi.shape != (8, self.size, 4):
            raise ValueError('Unexpected layered cylindrical P2/P1 layout')
        points, quadrature_weights, inner, outer, counts = [], [], [], [], []
        cells = np.arange(self.size)
        for (i, j), xyz, weight in zip(self.pairs, nodes, weights):
            if not len(xyz):
                continue
            x, y, z = np.asarray(xyz).T
            transformed = np.stack((self.cos[:, None]*x-self.sin[:, None]*y,
                                    self.sin[:, None]*x+self.cos[:, None]*y,
                                    self.dz[:, None]+z), axis=2)
            count = len(x)
            points.append(transformed.reshape(-1, 3))
            quadrature_weights.append(np.tile(weight, self.size))
            inner.append(np.repeat(self.inner_slots.index(i)*self.size+cells, count))
            outer.append(np.repeat(self.outer_slots.index(j)*self.size+cells, count))
            counts.append(np.full(self.size, count, dtype=np.int64))
        if not points:
            raise ValueError('Cylinder interface has no common quadrature points')
        xyz = np.concatenate(points)
        normals = xyz.copy()
        normals[:, 2] = 0.
        normals /= radius
        q = OverlayQuadrature(xyz, np.concatenate(quadrature_weights),
                              np.concatenate(inner), np.concatenate(outer),
                              np.r_[0, np.cumsum(np.concatenate(counts))])
        a, b = list(self.inner_slots), list(self.outer_slots)
        # The historical driver stores its velocity-only skew contribution
        # with trial/test transposed. Preserve it in the comparison port.
        return self.plan.assemble(q, coefficients[a].reshape(-1, 4, 4),
                                  coefficients[b].reshape(-1, 4, 4),
                                  vi[a].reshape(-1, 30), vi[b].reshape(-1, 30),
                                  pi[a].reshape(-1, 4)+self.pressure_offset,
                                  pi[b].reshape(-1, 4)+self.pressure_offset,
                                  velocity, radius, viscosity, h, penalty=100.,
                                  total=self.total, normals=normals,
                                  velocity_skew_sign=-1., threads=self.threads)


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


class CylinderTrace:
    """Extract face ownership and original hierarchical dofs from an NGSolve mesh.

    The mesh must contain both disjoint fluid submeshes. Pass global product
    velocity and pressure spaces, the global pressure offset, and boundary
    labels ordered side, bottom, top (or side only).
    """
    def __init__(self, mesh, velocity_space, pressure_space, pressure_offset, labels):
        from ngsolve import BND, VOL

        if len(labels) not in (1, 3) or len(set(labels))!=len(labels):
            raise ValueError('Use labels for either the side or the side and both caps')
        cells = list(mesh.Elements(VOL))
        velocities = list(velocity_space.Elements(VOL))
        pressures = list(pressure_space.Elements(VOL))
        face_ids = {name:[] for name in labels}
        for face in mesh.Elements(BND):
            if face.mat in face_ids:
                ids = tuple(sorted(v.nr for v in face.vertices))
                if len(ids)!=3:
                    raise ValueError('Cylinder assembly requires triangular traces')
                face_ids[face.mat].append(ids)
        if any(not faces for faces in face_ids.values()):
            raise ValueError('Missing a requested cylindrical boundary label')
        remaining = {key for faces in face_ids.values() for key in faces}
        owners = {}
        for cell in cells:
            ids = tuple(sorted(v.nr for v in cell.vertices))
            if len(ids)!=4:
                raise ValueError('Cylinder trace requires tetrahedral volume meshes')
            for omit in range(4):
                key = ids[:omit]+ids[omit+1:]
                if key in remaining:
                    if key in owners:
                        raise ValueError('Each sliding face needs a unique adjacent tetrahedron')
                    owners[key] = cell.nr
        groups = [np.array(face_ids[label]) for label in labels]
        try:
            indices = [owners[tuple(key)] for group in groups for key in group]
        except KeyError as error:
            raise ValueError('A cylinder face has no adjacent volume tetrahedron') from error
        self.groups = groups
        self.vertices = np.asarray([[v.nr for v in cells[i].vertices] for i in indices])
        self.velocity_dofs = np.asarray([velocities[i].dofs for i in indices])
        self.pressure_dofs = np.asarray([pressures[i].dofs for i in indices])+pressure_offset
        if self.velocity_dofs.shape!=(len(indices),30) or self.pressure_dofs.shape!=(len(indices),4):
            raise ValueError('Cylinder trace requires component-ordered P2/P1 dofs')

    def geometry(self, coordinates):
        """Use current physical coordinates, keeping all dof tables reusable."""
        coordinates = np.asarray(coordinates, dtype=float)
        faces = [coordinates[ids] for ids in self.groups]
        tets = coordinates[self.vertices]
        coefficient = np.linalg.inv(np.concatenate((tets,np.ones((len(tets),4,1))), axis=2))
        return faces[0], faces[1:] or None, coefficient
