"""Phase 3: natural frequencies of a part, solid or filled with a homogenised lattice.

No Fusion imports. Units: mm, N, tonne, s  ->  E in MPa, density in t/mm^3, f in Hz.

The part (a closed triangle mesh, e.g. an STL exported from Fusion) is split into cube
voxels; each becomes an 8-node brick element. Core voxels get the lattice's equivalent
smooth material (its full direction-dependent stiffness from Phase 2, and density x the
solid's density); voxels within `skin_mm` of the surface stay solid. Then the generalised
eigenproblem K u = w^2 M u gives the natural frequencies f = w / 2 pi.
"""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import fea_homogenize as fh
import tpms_core as tc

G_CM3_TO_T_MM3 = 1e-9


def isotropic_D(E, nu):
    return E * fh._elasticity_matrix(nu)


def brick_stiffness(h, D):
    """24x24 stiffness of a cube brick of side h for any 6x6 material matrix D."""
    g = 1 / np.sqrt(3)
    Ke = np.zeros((24, 24))
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                B = fh._strain_displacement(xi, eta, zeta, h)
                Ke += B.T @ D @ B * (h / 2) ** 3
    return Ke


def read_stl(path):
    """(N, 3, 3) triangle corners from a binary or ASCII STL."""
    with open(path, "rb") as fh_:
        data = fh_.read()
    if data[:5].lower() == b"solid" and b"facet" in data[:400]:
        nums = [list(map(float, line.split()[1:4]))
                for line in data.decode(errors="ignore").splitlines() if line.strip().startswith("vertex")]
        return np.array(nums).reshape(-1, 3, 3)
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(data[84:84 + 50 * count], dtype=rec)["v"].astype(np.float64)


def voxelize(tris, h):
    """Inside mask on a grid of cube voxels of side h (mm), plus the grid's origin.

    A voxel belongs to the part when its centre is inside the mesh.
    """
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    counts = np.maximum(1, np.round((hi - lo) / h).astype(int))
    centres = [lo[d] + h * (np.arange(counts[d]) + 0.5) for d in range(3)]
    mask = tc.inside_mask(tris, *centres)
    return mask, lo


def check_part(mask, h):
    """Problems that make a frequency answer meaningless, as a message (or None).

    Pieces joined only at an edge or a corner act as hinges, so only face-to-face
    contact counts as connected here.
    """
    from scipy.ndimage import label
    _, pieces = label(mask)
    fill = mask.sum() / mask.size
    if pieces > 1:
        return (f"The part splits into {pieces} separate pieces at {h:.2f} mm voxels and fills "
                f"only {fill * 100:.0f}% of its bounding box. A loose piece vibrates at 0 Hz.\n"
                "Did you export the generated LATTICE instead of the original SOLID body? The add-in "
                "hides the original after generating: show it again (eye icon in the browser), "
                "right-click it > Save As Mesh > STL.")
    return None


def wall_thickness(tris):
    """Typical wall thickness of the part (mm): the diameter of the largest ball that fits
    inside, ignoring small thick spots such as the corner where two walls meet.
    A block gives about its smallest side; a tube gives its wall, not its diameter."""
    from scipy.ndimage import distance_transform_edt
    span = np.ptp(tris.reshape(-1, 3), axis=0)
    h = max(span.min() / 48.0, span.max() / 200.0)
    mask, _ = voxelize(tris, h)
    if not mask.any():
        return float(span.min())
    depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1, 1:-1][mask]
    return float(min(2.0 * np.percentile(depth, 99.5) * h, span.min()))


def model_voxel_size(tris, across=8, at_least=4, budget=25_000, hard_cap=150_000):
    """Voxel size for the design model: `across` voxels through the part's wall where the
    budget allows, never fewer than `at_least`. Returns (h mm, wall mm, voxels across)."""
    span = np.ptp(tris.reshape(-1, 3), axis=0)
    wall = wall_thickness(tris)
    count = lambda n: float(np.prod(np.ceil(span / (wall / n))))
    n = across
    while n > at_least and count(n) > budget:
        n -= 1
    if count(n) > hard_cap:
        raise ValueError(f"this part is too thin for its size to model reliably (wall about "
                         f"{wall:.1f} mm in a part {span.max():.0f} mm long)")
    return wall / n, wall, n


def voxelize_fraction(tris, h, sub=3):
    """Like voxelize(), but each voxel gets the FRACTION of it inside the part (0..1), from
    sub^3 sample points. Curved and thin parts then have the right volume and stiffness
    instead of a staircase approximation. Returns (fraction array, grid origin)."""
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    counts = np.maximum(1, np.ceil((hi - lo) / h - 1e-9).astype(int))
    fine = h / sub
    centres = [lo[d] + fine * (np.arange(counts[d] * sub) + 0.5) for d in range(3)]
    inside = tc.inside_mask(tris, *centres)
    frac = inside.reshape(counts[0], sub, counts[1], sub, counts[2], sub).mean(axis=(1, 3, 5))
    return frac, lo


def voxel_size_for(tris, min_across=6, max_voxels=60_000):
    """Voxel side so the thinnest box dimension gets min_across voxels, within a budget."""
    span = np.ptp(tris.reshape(-1, 3), axis=0)
    h = span.min() / min_across
    while np.prod(np.ceil(span / h)) > max_voxels:
        h *= 1.1
    return float(h)


def skin_mask(mask, h, skin_mm):
    """Voxels within skin_mm of the part surface (they stay solid)."""
    if skin_mm <= 0:
        return np.zeros_like(mask)
    from scipy.ndimage import binary_erosion
    layers = max(1, int(round(skin_mm / h)))
    core = binary_erosion(mask, iterations=layers, border_value=0)
    return mask & ~core


def sample_triangles(tris, spacing):
    """Points spread over triangles no further apart than `spacing` (mm)."""
    points = [tris.reshape(-1, 3)]
    edge = np.max(np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2), axis=1)
    steps = np.maximum(1, np.ceil(edge / spacing).astype(int))
    for n in np.unique(steps):
        if n == 1:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        a, b = i[keep] / n, j[keep] / n
        weights = np.stack([1 - a - b, a, b], axis=1)                # barycentric grid
        points.append(np.einsum("pk,tkd->tpd", weights, tris[steps == n]).reshape(-1, 3))
    return np.concatenate(points)


def region_nodes(coords, region, h, origin):
    """Which model nodes belong to a clamped or loaded face.

    region is either a flat axis-aligned rectangle (axis, position mm, (lo, hi), (lo, hi)),
    or {"tris": (N, 3, 3) triangles of ANY face} (flat at an angle, a bolt hole, a curved
    surface): then the nodes within 0.6 voxels of that face are taken.
    """
    if isinstance(region, dict):
        from scipy.spatial import cKDTree
        samples = sample_triangles(np.asarray(region["tris"], dtype=float), h / 2.0)
        distance, _ = cKDTree(samples).query(coords, distance_upper_bound=0.6 * h)
        return np.isfinite(distance)
    axis, position, ext1, ext2 = region[:4]
    # the node plane nearest the face (the voxel model's surface is within h/2 of it)
    plane = np.round((position - origin[axis]) / h) * h + origin[axis]
    others = [a for a in range(3) if a != axis]
    on = np.abs(coords[:, axis] - plane) < 1e-6 * h + 1e-9
    for a, (lo_, hi_) in zip(others, (ext1, ext2)):
        on &= (coords[:, a] >= lo_ - 0.5 * h) & (coords[:, a] <= hi_ + 0.5 * h)
    return on


def region_force(region):
    return np.asarray(region["force"] if isinstance(region, dict) else region[4], dtype=float)


def clamped_node_coords(mask, h, clamp_regions, origin):
    """Coordinates (mm) of the model nodes held by the clamps (empty array if none)."""
    ii, jj, kk = np.nonzero(mask)
    ny, nz = mask.shape[1] + 1, mask.shape[2] + 1
    ids = np.unique(np.concatenate([((ii + dx) * ny + (jj + dy)) * nz + (kk + dz)
                                    for dx, dy, dz in fh._NODES]))
    coords = np.stack([ids // (ny * nz), (ids // nz) % ny, ids % nz], axis=1) * h \
        + np.asarray(origin, dtype=float)
    held = np.zeros(len(coords), dtype=bool)
    for region in clamp_regions:
        held |= region_nodes(coords, region, h, origin)
    return coords[held]


def solid_fraction(mask, h, skin_mm, origin=(0.0, 0.0, 0.0), slabs=None, cover=None):
    """Share of each voxel taken up by a solid skin of thickness skin_mm (0..1).

    Works for skins thinner than a voxel: the outer voxel layer is part skin, part lattice.
    slabs: None = skin everywhere, else [(axis, lo mm, hi mm)]: skin only where the
    coordinate along that axis lies in [lo, hi] (e.g. only near a clamped face).
    """
    frac = np.zeros(mask.shape)
    if skin_mm <= 0:
        return frac
    from scipy.ndimage import binary_erosion
    current, layer = mask, 0
    while layer * h < skin_mm and current.any():
        inner = binary_erosion(current, border_value=0)
        frac[current & ~inner] = min((skin_mm - layer * h) / h, 1.0)
        current, layer = inner, layer + 1
    if cover is not None:                               # per-voxel share (0..1) that may be skinned
        frac *= cover
    if slabs is not None:
        cover = np.zeros(mask.shape)
        for axis, lo, hi in slabs:
            centre = origin[axis] + h * (np.arange(mask.shape[axis]) + 0.5)
            inside = np.clip((np.minimum(centre + h / 2, hi) - np.maximum(centre - h / 2, lo)) / h, 0, 1)
            shape = [1, 1, 1]
            shape[axis] = -1
            cover = np.maximum(cover, inside.reshape(shape))
        frac *= cover
    return frac


def _build(mask, h, materials, mat_index, fixed_faces, weights, clamp_regions, origin, blend):
    """Assemble the voxel model. Returns (K over free dofs, lumped mass, rigid-body modes,
    free-dof mask, node coordinates mm, clamped?)."""
    ii, jj, kk = np.nonzero(mask)
    mi = None if blend is not None else mat_index[ii, jj, kk]
    w = np.ones(len(ii)) if weights is None else weights[ii, jj, kk].astype(np.float64)
    ny, nz = mask.shape[1] + 1, mask.shape[2] + 1
    nodes = np.empty((len(ii), 8), dtype=np.int64)
    for a, (dx, dy, dz) in enumerate(fh._NODES):
        nodes[:, a] = ((ii + dx) * ny + (jj + dy)) * nz + (kk + dz)
    used, compact = np.unique(nodes, return_inverse=True)
    compact = compact.reshape(nodes.shape)
    ndof = 3 * len(used)
    edofs = (3 * compact[:, :, None] + np.arange(3)).reshape(-1, 24)

    rows_l = np.repeat(np.arange(24), 24)
    cols_l = np.tile(np.arange(24), 24)
    K = sp.csr_matrix((ndof, ndof))
    mass = np.zeros(ndof)
    w_all = w
    share = None if blend is None else blend[ii, jj, kk].astype(np.float64)
    for m, (D, rho) in enumerate(materials):
        if share is None:
            sel = np.nonzero(mi == m)[0]
        else:
            if m > 1:
                break
            w = w_all * (share if m == 0 else 1.0 - share)
            sel = np.nonzero(w > 0)[0]
        if not len(sel):
            continue
        Ke = brick_stiffness(h, D).ravel()
        for start in range(0, len(sel), 8_000):           # small chunks keep memory low
            chunk = sel[start:start + 8_000]
            e = edofs[chunk].astype(np.int32)
            vals = (w[chunk, None] * Ke[None, :]).ravel()
            K = K + sp.csr_matrix((vals, (e[:, rows_l].ravel(), e[:, cols_l].ravel())),
                                  shape=(ndof, ndof))
        # lumped mass: 1/8 of each element's mass to each of its nodes
        np.add.at(mass, edofs[sel].ravel(), np.repeat(w[sel] * rho * h ** 3 / 8.0, 24))

    # Clamp nodes on the requested faces of the bounding box.
    nx_, ny_, nz_ = mask.shape
    ux, uy, uz = used // (ny * nz), (used // nz) % ny, used % nz
    face = {"xmin": ux == 0, "xmax": ux == nx_, "ymin": uy == 0, "ymax": uy == ny_,
            "zmin": uz == 0, "zmax": uz == nz_}
    fixed_nodes = np.zeros(len(used), dtype=bool)
    for f in fixed_faces:
        fixed_nodes |= face[f]
    coords = np.stack([ux, uy, uz], axis=1) * h + np.asarray(origin, dtype=float)
    for region in clamp_regions:
        on = region_nodes(coords, region, h, origin)
        if not on.any():
            raise ValueError("a clamped face does not touch the part's voxel model; pick a face "
                             "of this body")
        fixed_nodes |= on
    free = ~np.repeat(fixed_nodes, 3)
    K = K.tocsr()
    if not free.all():
        K = K[free][:, free]                            # drop clamped dofs (old copy is freed)
    m = mass[free]
    if fixed_faces and not fixed_nodes.any():
        raise ValueError(f"no part surface lies on {', '.join(fixed_faces)}: check the clamp face")

    # Rigid-body modes (3 translations + 3 rotations) of the free dofs: they guide the
    # multigrid accelerator and, for an unsupported part, are excluded from the answer.
    xyz = np.stack([ux, uy, uz], axis=1).astype(float) * h
    xyz -= xyz.mean(axis=0)
    rigid = np.zeros((len(used), 3, 6))
    for d in range(3):
        rigid[:, d, d] = 1.0
    rigid[:, 1, 3], rigid[:, 2, 3] = -xyz[:, 2], xyz[:, 1]       # rotation about x
    rigid[:, 0, 4], rigid[:, 2, 4] = xyz[:, 2], -xyz[:, 0]       # about y
    rigid[:, 0, 5], rigid[:, 1, 5] = -xyz[:, 1], xyz[:, 0]       # about z
    rigid = rigid.reshape(-1, 6)[free]

    clamped = bool(fixed_faces) or bool(clamp_regions)
    return K, m, rigid, free, coords, clamped


def solve_modes(mask, h, materials, mat_index, fixed_faces=(), n_modes=6, verbose=False,
                weights=None, clamp_regions=(), origin=(0.0, 0.0, 0.0), blend=None, warm=None):
    """Natural frequencies (Hz) and mode count of a voxel part.

    warm: optional dict reused between calls on the SAME part (same voxels and clamps); the
    previous mode shapes start the next solve, which makes design searches several times faster.

    blend: optional per-voxel share a (0..1); each voxel is then a mix of the first two
    materials, a x materials[0] + (1 - a) x materials[1], and mat_index is ignored. Used
    for a solid skin over a lattice core (see solid_fraction).

    materials: list of (D 6x6 in MPa, density in t/mm^3); mat_index: per-voxel index into it.
    fixed_faces: e.g. ("xmin",) clamps every node on that face of the bounding box.
    With no fixed faces the 6 rigid-body modes (~0 Hz) are dropped.
    weights: optional per-voxel factor on both stiffness and mass (the filled fraction of
    a partly filled voxel, used to model the real lattice geometry in Gate 3).
    clamp_regions: flat faces held fixed, each (axis 0/1/2, position mm, (lo, hi) of the
    first other axis, (lo, hi) of the second) in the same coordinates as origin, the grid's
    corner from voxelize(). This is how faces picked in Fusion are clamped.
    """
    t0 = time.time()
    K, m, rigid, free, coords, clamped = _build(mask, h, materials, mat_index, fixed_faces,
                                                weights, clamp_regions, origin, blend)
    n_voxels = int(mask.sum())

    # Scale to O(1) numbers so the tolerance means the same for every part and material.
    k_scale, m_scale = np.median(K.diagonal()), np.median(m)
    K.data /= k_scale                                   # in place: no second copy of K
    Ms = sp.diags(m / m_scale)
    freqs = _lowest_modes(K, Ms, rigid, n_modes, constrain_rigid=not clamped, warm=warm)
    freqs = np.sqrt(np.maximum(freqs, 0.0) * k_scale / m_scale) / (2 * np.pi)
    if verbose:
        print(f"    {n_voxels:,} voxels, {K.shape[0]:,} dof, {time.time() - t0:.1f} s")
    return freqs


def solve_static(mask, h, materials, mat_index, loads, fixed_faces=(), weights=None,
                 clamp_regions=(), origin=(0.0, 0.0, 0.0), blend=None):
    """Deflection of a clamped voxel part under forces. Units mm, N, MPa.

    loads: [(axis, position mm, (lo, hi), (lo, hi), (Fx, Fy, Fz) in N)]: a flat face, given
    like a clamp region, with a total force spread evenly over it; or, for any face,
    {"tris": triangles, "force": (Fx, Fy, Fz)} (see region_nodes).
    Returns {"max_mm": largest displacement anywhere, "at_load_mm": average displacement of
    the loaded faces along the force, "u": (nodes, 3) displacements, "coords": node positions}.
    """
    K, m, rigid, free, coords, clamped = _build(mask, h, materials, mat_index, fixed_faces,
                                                weights, clamp_regions, origin, blend)
    if not clamped:
        raise ValueError("a load case needs at least one clamped face")
    force = np.zeros((len(coords), 3))
    loaded = np.zeros(len(coords), dtype=bool)
    for region in loads:
        on = region_nodes(coords, region, h, origin)
        if not on.any():
            raise ValueError("a loaded face does not touch the part's voxel model; pick a face "
                             "of this body")
        force[on] += region_force(region) / on.sum()
        loaded |= on
    f = force.ravel()[free]
    if not np.any(f):
        raise ValueError("the load is zero, or it is applied only to clamped faces")
    import pyamg
    ml = pyamg.smoothed_aggregation_solver(K, B=rigid, max_coarse=300)
    scale = np.abs(f).max()
    x, info = spla.cg(K, f / scale, rtol=1e-8, maxiter=3000, M=ml.aspreconditioner(cycle="V"))
    if info != 0:
        raise RuntimeError("the static solver did not converge")
    u = np.zeros(force.size)
    u[free] = x * scale
    u = u.reshape(-1, 3)
    total = np.linalg.norm(force.sum(axis=0))
    direction = force.sum(axis=0) / total if total > 0 else np.zeros(3)
    return {"max_mm": float(np.linalg.norm(u, axis=1).max()),
            "at_load_mm": float((u[loaded] @ direction).mean()), "u": u, "coords": coords}


def _lowest_modes(K, M, rigid, n_modes, constrain_rigid, tol=1e-5, maxiter=800, smooth="jacobi",
                  warm=None):
    """Smallest eigenvalues of K x = lam M x with LOBPCG + algebraic multigrid.

    Memory stays proportional to the model (no matrix factorisation), so fine voxel models
    of 3D parts fit on a laptop. For an unsupported part the rigid-body modes are kept out.
    """
    import pyamg

    # An unsupported part's K is singular; the accelerator gets a slightly shifted copy.
    # A clamped part's K is fine as it is, which saves a whole copy of the matrix.
    shifted = (K + 1e-6 * M).tocsr() if constrain_rigid else K
    ml = pyamg.smoothed_aggregation_solver(shifted, B=rigid, max_coarse=300,
                                           smooth=smooth if smooth else None)
    P = ml.aspreconditioner(cycle="V")
    block = n_modes + 2
    X = None if warm is None else warm.get("X")
    if X is None or X.shape != (K.shape[0], block):
        X = np.random.default_rng(0).standard_normal((K.shape[0], block))
    Y = rigid if constrain_rigid else None
    # The residual tolerance is loose on purpose: eigenvalue error goes as its square.
    vals, vectors = spla.lobpcg(K, X, B=M, M=P, Y=Y, largest=False, tol=tol, maxiter=maxiter)
    if warm is not None:
        warm["X"] = vectors
    return np.sort(vals)[:n_modes]


def part_frequencies(mask, h, solid, lattice=None, skin_mm=0.0, fixed_faces=(), n_modes=6,
                     clamp_regions=(), origin=(0.0, 0.0, 0.0)):
    """Frequencies of the part all solid (lattice=None) or lattice-filled with a solid skin.

    solid / lattice: (D, density t/mm^3).
    """
    mat_index = np.zeros(mask.shape, dtype=np.int8)
    materials = [solid]
    if lattice is not None:
        materials.append(lattice)
        mat_index[mask] = 1
        mat_index[skin_mask(mask, h, skin_mm)] = 0
    return solve_modes(mask, h, materials, mat_index, fixed_faces, n_modes,
                       clamp_regions=clamp_regions, origin=origin)
