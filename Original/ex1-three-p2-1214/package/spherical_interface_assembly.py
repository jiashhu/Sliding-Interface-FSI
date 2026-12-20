"""Assemble the existing spherical Nitsche forms on overlay quadrature.

The scalar P2/P1 basis evaluator is supplied by the existing driver. Values
and physical gradients are evaluated at the exact spherical points by ambient
polynomial extension, without pulling the points back onto planar faces.
Patch contributions are integrated before sparse scatter, so the increased
quadrature count does not create an array of every local entry at every point.
"""

import numpy as np
from scipy import sparse


def assemble_spherical_interface_python(quadrature, incoe_matrix, outcoe_matrix,
                                 V_dof_int, V_dof_out, p_dof_int, p_dof_out,
                                 unvec, radius, mu, h, all_dof, basis_evaluator,
                                 penalty=10.0, center=None, *, normals=None):
    """Return CSR matrix with the drivers' original viscosity/convection signs.

    Velocity dofs on each tetrahedron have three groups of ten scalar P2
    coefficients. Each pressure has four P1 coefficients. All dof arrays use
    global indices. Every paired skew term uses one shared quadrature rule and
    is formed together with its negative transpose.
    """
    if radius <= 0 or h <= 0 or penalty < 0 or mu < 0:
        raise ValueError("Require radius,h > 0 and penalty,mu >= 0")
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float)
    levels = []
    rows, cols, values = [], [], []

    def flush():
        if not values:
            return
        block = sparse.coo_matrix((np.concatenate(values),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(all_dof, all_dof)).tocsr()
        # Binary accumulation avoids repeatedly copying a growing global matrix.
        level = 0
        while level < len(levels) and levels[level] is not None:
            block = levels[level] + block
            levels[level] = None
            level += 1
        if level == len(levels):
            levels.append(block)
        else:
            levels[level] = block
        rows.clear()
        cols.clear()
        values.clear()

    for patch in range(quadrature.patch_count):
        start, end = quadrature.patch_offsets[patch:patch + 2]
        x = quadrature.points[start:end]
        w = quadrature.weights[start:end]
        ipos = quadrature.inner_faces[start:end]
        opos = quadrature.outer_faces[start:end]
        if not np.all(ipos == ipos[0]) or not np.all(opos == opos[0]):
            raise ValueError("Each quadrature patch must have one adjacent element on each side")
        i, j = ipos[0], opos[0]
        pi, ui, gix, giy, giz = basis_evaluator(incoe_matrix, ipos, x[:, 0:1], x[:, 1:2], x[:, 2:3])
        po, uo, gox, goy, goz = basis_evaluator(outcoe_matrix, opos, x[:, 0:1], x[:, 1:2], x[:, 2:3])
        normal = (x - c) / radius if normals is None else normals[start:end]
        jump = np.hstack((ui, -uo))
        pressure = 0.5 * np.hstack((pi, po))
        gradient = -0.5 * mu * np.stack((np.hstack((gix, gox)),
                                        np.hstack((giy, goy)),
                                        np.hstack((giz, goz))), axis=-1)
        vi = np.asarray(V_dof_int[i]).reshape(3, 10)
        vo = np.asarray(V_dof_out[j]).reshape(3, 10)
        vdofs = np.hstack((vi, vo))
        dofs = np.concatenate((vdofs.ravel(), p_dof_int[i], p_dof_out[j]))
        local = np.zeros((68, 68))
        gn = np.einsum("qka,qa->qk", gradient, normal)
        for a in range(3):
            row = slice(20 * a, 20 * (a + 1))
            local[row, 60:] = jump.T @ (w[:, None] * normal[:, a:a + 1] * pressure)
            for b in range(3):
                col = slice(20 * b, 20 * (b + 1))
                traction = gradient[:, :, a] * normal[:, b:b + 1]
                if a == b:
                    traction = traction + gn
                local[row, col] = jump.T @ (w[:, None] * traction)

        zin = np.sum((ui @ unvec[vi].T) * normal, axis=1)
        zout = np.sum((uo @ unvec[vo].T) * normal, axis=1)
        advected_average = 0.25 * np.hstack((ui * zin[:, None], uo * zout[:, None]))
        convection = jump.T @ (w[:, None] * advected_average)
        for a in range(3):
            block = slice(20 * a, 20 * (a + 1))
            local[block, block] += convection
        local = local - local.T

        penalty_matrix = (penalty / h) * (jump.T @ (w[:, None] * jump))
        for a in range(3):
            block = slice(20 * a, 20 * (a + 1))
            local[block, block] += penalty_matrix

        row, col = np.nonzero(local)
        rows.append(dofs[row])
        cols.append(dofs[col])
        values.append(local[row, col])
        if (patch + 1) % 64 == 0:
            flush()
    flush()
    result = sparse.csr_matrix((all_dof, all_dof))
    for block in levels:
        if block is not None:
            result = result + block
    result.eliminate_zeros()
    return result


def assemble_spherical_interface(quadrature, incoe_matrix, outcoe_matrix,
                                 V_dof_int, V_dof_out, p_dof_int, p_dof_out,
                                 unvec, radius, mu, h, all_dof, basis_evaluator,
                                 penalty=10.0, center=None, backend=None):
    """Dispatch the original tetrahedral basis layout to C++ or NumPy.

    FSI_INTERFACE_BACKEND=auto uses the native kernel when explicitly built.
    Set python for the reference implementation or cpp to require native code.
    """
    import os
    backend = backend or os.environ.get('FSI_INTERFACE_BACKEND', 'auto')
    if backend not in ['auto', 'cpp', 'python']:
        raise ValueError('Interface backend must be auto, cpp, or python')
    if backend != 'python':
        from native_interface import available, assemble_native
        if backend == 'cpp' or available():
            return assemble_native(quadrature, incoe_matrix, outcoe_matrix,
                V_dof_int, V_dof_out, p_dof_int, p_dof_out, unvec, radius, mu,
                h, all_dof, penalty=penalty, center=center)
    return assemble_spherical_interface_python(quadrature, incoe_matrix, outcoe_matrix,
                V_dof_int, V_dof_out, p_dof_int, p_dof_out, unvec, radius, mu,
                h, all_dof, basis_evaluator, penalty=penalty, center=center)
