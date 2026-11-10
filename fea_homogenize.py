"""Periodic voxel FEA: effective stiffness of one TPMS unit cell (no Fusion imports).

Method (standard numerical homogenisation):
  * The unit cell (side 1) is split into n^3 cube voxels; each becomes an 8-node brick
    element whose modulus is (fraction of the voxel filled with material) x Es.
    Partly filled voxels make the result converge much faster than all-or-nothing voxels.
  * Displacement = (average strain) . x  +  a periodic fluctuation. Periodicity is built
    into the numbering: nodes on opposite faces of the cell are the same node.
  * Six unit average strains are applied in turn; the average stress from each gives one
    column of the 6x6 stiffness matrix C. Then E_i = 1 / S_ii with S = C^-1.

Everything is relative to Es (the solid's modulus), so results are dimensionless and do
not depend on cell size: E*/Es is what the Gibson-Ashby fit needs.
"""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import tpms_core as tc

VOIGT = ["xx", "yy", "zz", "yz", "xz", "xy"]
# Local node offsets of an 8-node brick (standard ordering).
_NODES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                   [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


# ---------------------------------------------------------------------------
# Element matrices
# ---------------------------------------------------------------------------
def _elasticity_matrix(nu):
    """Isotropic D (Voigt, engineering shear) for E = 1."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1.0 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _strain_displacement(xi, eta, zeta, h):
    """6x24 B matrix of a cube brick of side h at natural coordinates (xi, eta, zeta)."""
    s = 2 * _NODES - 1                                  # node signs, -1 or +1
    dN = np.empty((8, 3))
    dN[:, 0] = s[:, 0] * (1 + s[:, 1] * eta) * (1 + s[:, 2] * zeta) / 8
    dN[:, 1] = s[:, 1] * (1 + s[:, 0] * xi) * (1 + s[:, 2] * zeta) / 8
    dN[:, 2] = s[:, 2] * (1 + s[:, 0] * xi) * (1 + s[:, 1] * eta) / 8
    dN *= 2.0 / h                                       # d/dx = (2/h) d/dxi
    B = np.zeros((6, 24))
    for a in range(8):
        bx, by, bz = dN[a]
        c = 3 * a
        B[0, c], B[1, c + 1], B[2, c + 2] = bx, by, bz
        B[3, c + 1], B[3, c + 2] = bz, by
        B[4, c], B[4, c + 2] = bz, bx
        B[5, c], B[5, c + 1] = by, bx
    return B


def element_matrices(h, nu):
    """Stiffness Ke (24x24) for E = 1, and B at the centre (= element-average strain)."""
    D = _elasticity_matrix(nu)
    g = 1 / np.sqrt(3)
    Ke = np.zeros((24, 24))
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                B = _strain_displacement(xi, eta, zeta, h)
                Ke += B.T @ D @ B * (h / 2) ** 3
    return Ke, _strain_displacement(0, 0, 0, h), D


# ---------------------------------------------------------------------------
# Geometry -> voxel fill fractions
# ---------------------------------------------------------------------------
def fill_fractions(surface, kind, t, n, sub=3):
    """Fraction of each of n^3 voxels inside material, from sub^3 samples per voxel."""
    m = n * sub
    s = ((np.arange(m) + 0.5) / m * tc.TWO_PI).astype(np.float32)
    X, Y, Z = s[:, None, None], s[None, :, None], s[None, None, :]
    inside = tc.material_field(np.broadcast_to(surface(X, Y, Z), (m, m, m)), kind,
                               np.float32(t)) <= 0
    return inside.reshape(n, sub, n, sub, n, sub).mean(axis=(1, 3, 5))


# ---------------------------------------------------------------------------
# Periodic homogenisation
# ---------------------------------------------------------------------------
def homogenize(frac, nu=0.35, tol=1e-6, min_fill=1e-3, cubic=False, verbose=False):
    """Effective 6x6 stiffness C/Es of a periodic cell given voxel fill fractions.

    cubic=True runs only 2 of the 6 load cases (zz and yz) and fills C by cubic symmetry,
    which all five built-in TPMS have; about 3x faster. Custom equations need cubic=False.
    Returns a dict with C, S, E (Ex, Ey, Ez)/Es, density, zener anisotropy and timings.
    """
    t0 = time.time()
    n = frac.shape[0]
    h = 1.0 / n
    Ke, Bc, D = element_matrices(h, nu)

    ii, jj, kk = np.nonzero(frac > min_fill)
    rho = frac[ii, jj, kk].astype(np.float64)
    # Periodic node numbering: index (i % n, j % n, k % n).
    nodes = np.empty((len(rho), 8), dtype=np.int64)
    for a, (dx, dy, dz) in enumerate(_NODES):
        nodes[:, a] = ((ii + dx) % n) * n * n + ((jj + dy) % n) * n + (kk + dz) % n
    used, compact = np.unique(nodes, return_inverse=True)
    compact = compact.reshape(nodes.shape)
    ndof = 3 * len(used)
    edofs = (3 * compact[:, :, None] + np.arange(3)).reshape(-1, 24).astype(np.int64)

    # Assemble K in chunks to keep memory modest.
    K = sp.csr_matrix((ndof, ndof))
    rows_local = np.repeat(np.arange(24), 24)
    cols_local = np.tile(np.arange(24), 24)
    ke_flat = Ke.ravel()
    for start in range(0, len(rho), 40_000):
        e = slice(start, start + 40_000)
        r = edofs[e][:, rows_local].ravel()
        c = edofs[e][:, cols_local].ravel()
        v = (rho[e, None] * ke_flat[None, :]).ravel()
        K = K + sp.csr_matrix((v, (r, c)), shape=(ndof, ndof))
    K.sum_duplicates()
    # Tiny diagonal shift: removes the rigid translations and any loose fragment.
    shift = 1e-9 * K.diagonal().mean()
    K = (K + shift * sp.identity(ndof, format="csr")).tocsr()
    t_assembly = time.time() - t0

    try:                                               # algebraic multigrid if available
        import pyamg
        B = np.kron(np.ones((len(used), 1)), np.eye(3))  # rigid translations
        ml = pyamg.smoothed_aggregation_solver(K, B=B, max_coarse=500)
        M = ml.aspreconditioner(cycle="V")
        solver = "CG + AMG"
    except ImportError:
        M = sp.diags(1.0 / K.diagonal())
        solver = "CG + Jacobi"

    x_local = _NODES * h                               # node positions in an element
    C = np.zeros((6, 6))
    iterations = []
    for k in ((2, 3) if cubic else range(6)):
        eps = np.zeros(6)
        eps[k] = 1.0
        strain = np.array([[eps[0], eps[5] / 2, eps[4] / 2],
                           [eps[5] / 2, eps[1], eps[3] / 2],
                           [eps[4] / 2, eps[3] / 2, eps[2]]])
        u0 = (x_local @ strain.T).ravel()             # macro displacement at element nodes
        fe = Ke @ u0
        f = np.zeros(ndof)
        np.add.at(f, edofs, -rho[:, None] * fe[None, :])
        count = [0]

        def cb(_):
            count[0] += 1
        u, info = spla.cg(K, f, rtol=tol, maxiter=4000, M=M, callback=cb)
        if info != 0:
            raise RuntimeError(f"solver did not converge for load case {VOIGT[k]}")
        iterations.append(count[0])
        ue = u[edofs] + u0[None, :]                    # total element displacements
        avg_strain = ue @ Bc.T                          # (n_el, 6)
        stress = (rho[:, None] * avg_strain) @ D.T      # element stresses (E = 1)
        C[:, k] = stress.sum(axis=0) * h ** 3          # cell volume is 1
        if verbose:
            print(f"    load case {VOIGT[k]}: {count[0]} iterations")

    if cubic:                                           # C11 = C22 = C33, C12 = C13 = C23, C44 = C55 = C66
        c11, c12, c44 = C[2, 2], 0.5 * (C[0, 2] + C[1, 2]), C[3, 3]
        C = np.zeros((6, 6))
        C[:3, :3] = c12
        C[np.arange(3), np.arange(3)] = c11
        C[np.arange(3, 6), np.arange(3, 6)] = c44
    C = 0.5 * (C + C.T)
    S = np.linalg.inv(C)
    E_diag = directional_modulus(S, (1, 1, 1))
    E = 1.0 / np.diag(S)[:3]
    G = 1.0 / np.diag(S)[3:]
    c11 = C[[0, 1, 2], [0, 1, 2]].mean()
    c12 = C[[0, 0, 1], [1, 2, 2]].mean()
    c44 = C[[3, 4, 5], [3, 4, 5]].mean()
    return {
        "C": C, "S": S, "E": E, "G": G, "E_mean": float(E.mean()), "E_diag": E_diag,
        "E_spread": float((E.max() - E.min()) / E.mean()),
        "zener": float(2 * c44 / (c11 - c12)) if c11 != c12 else float("nan"),
        "density": float(frac.mean()), "voxels": n, "elements": int(len(rho)),
        "dofs": ndof, "solver": solver, "iterations": iterations,
        "seconds": round(time.time() - t0, 2), "assembly_seconds": round(t_assembly, 2),
    }


def directional_modulus(S, direction):
    """Young's modulus for uniaxial stress along any direction: 1/E = v^T S v (Voigt)."""
    n = np.asarray(direction, dtype=float)
    n = n / np.linalg.norm(n)
    v = np.array([n[0] ** 2, n[1] ** 2, n[2] ** 2, n[1] * n[2], n[0] * n[2], n[0] * n[1]])
    return float(1.0 / (v @ S @ v))


def voxels_for(surface, kind, t, min_res=40, per_wall=4.0, max_res=80, network_res=56):
    """Voxels per cell: sheets so a wall spans about per_wall voxels; networks a fixed 56.

    Network results at 56 were checked against 64 for all five topologies.
    """
    if kind != "sheet":
        return network_res
    wall_rel = tc.wall_thickness_mm(surface, t, 1.0)    # wall / cell size
    return int(min(max_res, max(min_res, np.ceil(per_wall / wall_rel))))


def cell_stiffness(surface, kind, t, nu=0.35, res=None, cubic=False, verbose=False):
    """E*/Es and friends for one TPMS cell at threshold t."""
    n = res or voxels_for(surface, kind, t)
    return homogenize(fill_fractions(surface, kind, t, n), nu=nu, cubic=cubic, verbose=verbose)
