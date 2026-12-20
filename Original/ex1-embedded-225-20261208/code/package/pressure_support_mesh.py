"""Preserve surface faces while repairing all-Dirichlet tetrahedra."""
import numpy as np


def split_boundary_only_cells(mesh, dirichlet):
    """Split all-Dirichlet tetrahedra at their barycentres, preserving faces."""
    import ngsolve as ng
    from netgen.meshing import Element2D, Element3D, FaceDescriptor, Mesh, MeshPoint, Pnt

    space = ng.H1(mesh, order=2, dirichlet=dirichlet)
    free = space.FreeDofs()
    cells = list(space.Elements(ng.VOL))
    split = {cell.nr for cell in cells if not any(d >= 0 and free[d] for d in cell.dofs)}
    if not split:
        return mesh, 0

    result = Mesh(dim=3)
    labels = list(dict.fromkeys(mesh.GetBoundaries()))
    descriptors = {}
    for i, label in enumerate(labels, 1):
        descriptors[label] = result.Add(FaceDescriptor(bc=i, domin=1, domout=0, surfnr=i))
        result.SetBCName(i-1, label)
    xyz = np.array([v.point for v in mesh.vertices])
    points = [result.Add(MeshPoint(Pnt(*point))) for point in xyz]
    for face in mesh.Elements(ng.BND):
        result.Add(Element2D(descriptors[face.mat], [points[v.nr] for v in face.vertices]))
    for cell in cells:
        vertices = [v.nr for v in cell.vertices]
        corners = [points[v] for v in vertices]
        if cell.nr not in split:
            result.Add(Element3D(1, corners))
            continue
        center = result.Add(MeshPoint(Pnt(*xyz[vertices].mean(axis=0))))
        for i in range(4):
            child = corners.copy()
            child[i] = center
            result.Add(Element3D(1, child))
    return ng.Mesh(result), len(split)
