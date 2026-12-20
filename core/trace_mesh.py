"""Face ownership and element data on either side of a sliding interface."""
import numpy as np

class InterfaceTrace:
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
