"""TPMS math core. No Fusion imports, so everything here runs and tests on plain Python.

Units: millimetres everywhere in this module. The Fusion layer converts to/from cm.
"""
import numpy as np

TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# 1. Implicit equations. Inputs are already scaled: x = 2*pi*X / cell_size.
# ---------------------------------------------------------------------------
def _gyroid(x, y, z):
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _diamond(x, y, z):
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


def _primitive(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)


def _iwp(x, y, z):
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return 2.0 * (cx * cy + cy * cz + cz * cx) - (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z))


def _neovius(x, y, z):
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz


SURFACES = {
    "Gyroid": _gyroid,
    "Diamond": _diamond,
    "Primitive": _primitive,
    "IWP": _iwp,
    "Neovius": _neovius,
}


def custom_surface(expression):
    """Turn a user-typed equation in x, y, z into a surface function.

    Only numpy maths names are exposed. Example: "sin(x)*cos(y) + 0.3*cos(2*z)".
    """
    allowed = {name: getattr(np, name) for name in
               ("sin", "cos", "tan", "abs", "sqrt", "exp", "pi")}
    code = compile(expression, "<tpms-equation>", "eval")
    for name in code.co_names:
        if name not in allowed and name not in ("x", "y", "z"):
            raise ValueError(f"'{name}' is not allowed in a TPMS equation")

    def f(x, y, z):
        return eval(code, {"__builtins__": {}}, {**allowed, "x": x, "y": y, "z": z})
    return f


# Below these relative densities the solid of a NETWORK type pinches off into separate
# pieces (measured by FEA: stiffness drops to zero). Sheet types stay connected.
# Approximate (found at 32 voxels per cell), so a safety margin is applied on top.
MIN_CONNECTED_DENSITY = {
    ("Diamond", "network"): 0.067,
    ("IWP", "network"): 0.096,
    ("Primitive", "network"): 0.210,
    ("Neovius", "network"): 0.334,
}
CONNECTIVITY_MARGIN = 0.05


def connectivity_check(topology, kind, density):
    """(error or None, warning or None) for a lattice that may fall apart at this density."""
    limit = MIN_CONNECTED_DENSITY.get((topology, kind))
    if limit is None:
        return None, None
    if density < limit:
        return (f"{topology} {kind} falls apart into separate pieces below about "
                f"{limit * 100:.0f}% density (this is {density * 100:.0f}%). Raise the density, "
                f"or use {topology} sheet, which stays connected"), None
    if density < limit + CONNECTIVITY_MARGIN:
        return None, (f"Close to where {topology} {kind} falls apart (about {limit * 100:.0f}%): "
                      "the necks between cells are thin and weak")
    return None, None


def default_densities(topology, kind, count=5):
    """Evenly spread test densities that stay safely connected."""
    limit = MIN_CONNECTED_DENSITY.get((topology, kind), 0.0)
    lo = max(0.15, limit + CONNECTIVITY_MARGIN)
    if lo <= 0.15 and count == 5:
        return [0.15, 0.20, 0.25, 0.30, 0.40]          # the standard set used so far
    lo = float(np.ceil(lo * 100 - 1e-9) / 100)        # round UP, never below the safe limit
    hi = max(0.40, lo + 0.15)
    return [round(float(x), 2) for x in np.linspace(lo, hi, count)]


# Cells cut by the part's surface are weaker than whole cells, so a part with few cells
# across is softer than the smooth-material model says. Measured: real stiffness / model
# stiffness for a slender block in bending (the worst case) with 4 cells across, each
# lattice at its lowest tested density, full lattice geometry against the model.
SURFACE_STIFFNESS_AT_4_CELLS = {
    ("Gyroid", "sheet"): 0.864, ("Gyroid", "network"): 0.745,
    ("Diamond", "sheet"): 0.982, ("Diamond", "network"): 0.775,
    ("Primitive", "sheet"): 0.864, ("Primitive", "network"): 0.958,
    ("IWP", "sheet"): 0.978, ("IWP", "network"): 1.0,
    ("Neovius", "sheet"): 0.988, ("Neovius", "network"): 0.936,
}


def surface_stiffness_factor(topology, kind, cells_across):
    """Real / model stiffness of an unskinned lattice part with this many cells across.

    The shortfall shrinks in proportion to 1 / cells (the cut layer is a smaller share of
    a part with more cells; checked on Gyroid sheet at 4 and 6 cells). Never above 1.
    """
    at_4 = SURFACE_STIFFNESS_AT_4_CELLS.get((topology, kind))
    if at_4 is None or not cells_across:
        return 1.0
    shortfall = min((1.0 - at_4) * 4.0 / cells_across, 0.6)
    return 1.0 - max(shortfall, 0.0)


def get_surface(name_or_expr):
    return SURFACES.get(name_or_expr) or custom_surface(name_or_expr)


# ---------------------------------------------------------------------------
# 2. Turning the surface into a solid: sheet (thin walls) or network (solid).
#    Convention: material where field <= 0.
# ---------------------------------------------------------------------------
def material_field(f_values, kind, t):
    if kind == "sheet":
        return np.abs(f_values) - t          # wall of half-thickness t around f = 0
    if kind == "network":
        return f_values - t                  # one side of the surface, shifted by t
    raise ValueError("kind must be 'sheet' or 'network'")


def unit_cell_values(surface, n=64):
    """Surface values on an n^3 grid covering exactly one unit cell (periodic)."""
    s = np.linspace(0.0, TWO_PI, n, endpoint=False, dtype=np.float32)
    x, y, z = np.meshgrid(s, s, s, indexing="ij")
    return surface(x, y, z).astype(np.float32)


def relative_density(surface, kind, t, n=64, f_cell=None):
    f_cell = unit_cell_values(surface, n) if f_cell is None else f_cell
    return float(np.mean(material_field(f_cell, kind, t) <= 0.0))


def solve_threshold(surface, kind, target_density, n=64, tol=1e-4):
    """Property-first input: find the level-set threshold t for a target relative density."""
    if not 0.0 < target_density < 1.0:
        raise ValueError("target relative density must be between 0 and 1")
    f_cell = unit_cell_values(surface, n)
    lo, hi = float(f_cell.min()), float(f_cell.max())
    if kind == "sheet":
        lo, hi = 0.0, float(np.abs(f_cell).max())
    for _ in range(60):                      # density rises monotonically with t
        mid = 0.5 * (lo + hi)
        if relative_density(surface, kind, mid, f_cell=f_cell) < target_density:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def density_for_stiffness(E_target_mpa, E_s_mpa, C, n):
    """Phase 2 inverse: relative density that gives a target lattice modulus (Gibson-Ashby)."""
    return (E_target_mpa / (C * E_s_mpa)) ** (1.0 / n)


def resolution_for(surface, kind, density, cell_size_mm, lowest=12, highest=48, default=20):
    """Voxels per cell so sheet walls are meshed without holes.

    Measured on all five sheet lattices: walls come out whole (under 3% of material lost)
    once they span 1.5 voxels. Network lattices have thick struts, so the default is enough.
    """
    if kind != "sheet":
        return default
    t = solve_threshold(surface, kind, density, n=48)
    wall = wall_thickness_mm(surface, t, cell_size_mm, n=48)
    needed = int(np.ceil(1.5 * cell_size_mm / wall))
    needed += needed % 2                                # even
    return int(min(max(needed, lowest), highest))


def wall_thickness_mm(surface, t, cell_size_mm, n=96):
    """Approximate sheet wall thickness: 2t / mean |grad f| on the mid-surface.

    Used for manufacturability checks (compare with the printer's minimum wall).
    """
    f = unit_cell_values(surface, n)
    h = cell_size_mm / n
    gx, gy, gz = np.gradient(np.pad(f, 1, mode="wrap"), h)
    g = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)[1:-1, 1:-1, 1:-1]
    near = np.abs(f) < 0.05 * np.abs(f).max()
    return float(2.0 * t / g[near].mean())


# ---------------------------------------------------------------------------
# 3. Clipping to the user's body: inside/outside mask from its triangle mesh.
# ---------------------------------------------------------------------------
def inside_mask(tri_vertices, xs, ys, zs):
    """Boolean mask (len(xs), len(ys), len(zs)): True where the point is inside the mesh.

    Casts a ray along +z through every (x, y) column and fills between hit pairs.
    tri_vertices: (N, 3, 3) array of triangle corners in mm. Mesh must be closed.

    A ray through an edge shared by two triangles is reported twice; those are merged only
    when both triangles face the same way (up or down). Two faces lying exactly on top of
    each other and facing opposite ways (the rim of a hole meeting an end cap) stay as two
    hits and cancel, as they should.
    """
    nx, ny, nz = len(xs), len(ys), len(zs)
    hits = [[[] for _ in range(ny)] for _ in range(nx)]
    for tri in tri_vertices:
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = tri
        i0, i1 = np.searchsorted(xs, [min(x0, x1, x2), max(x0, x1, x2)])
        j0, j1 = np.searchsorted(ys, [min(y0, y1, y2), max(y0, y1, y2)])
        if i0 >= i1 or j0 >= j1:
            continue
        px, py = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-12:
            continue                          # triangle seen edge-on from +z
        a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
        b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
        c = 1.0 - a - b
        ok = (a >= 0) & (b >= 0) & (c >= 0)
        zhit = a * z0 + b * z1 + c * z2
        facing = 1.0 if det > 0 else -1.0
        for ii, jj in zip(*np.nonzero(ok)):
            hits[i0 + ii][j0 + jj].append((round(float(zhit[ii, jj]), 7), facing))
    mask = np.zeros((nx, ny, nz), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            if not hits[i][j]:
                continue
            zh = [z for z, _ in sorted(set(hits[i][j]))]
            for k in range(0, len(zh) - 1, 2):
                mask[i, j, (zs >= zh[k]) & (zs <= zh[k + 1])] = True
    return mask


def _smooth(a, passes=2):
    """Cheap 3x3x3 box blur so the clipped boundary is not stair-stepped."""
    for _ in range(passes):
        for ax in range(3):
            p = np.pad(a, [(1, 1) if d == ax else (0, 0) for d in range(3)], mode="edge")
            sl = [slice(None)] * 3
            parts = []
            for off in (0, 1, 2):
                sl[ax] = slice(off, off + a.shape[ax])
                parts.append(p[tuple(sl)])
            a = (parts[0] + parts[1] + parts[2]) / 3.0
    return a


# ---------------------------------------------------------------------------
# 4. Full lattice mesh.
# ---------------------------------------------------------------------------
MAX_VOXELS = 24_000_000      # about 100 MB per float32 grid; keeps Fusion responsive


def grid_shape(bbox_min, bbox_max, cell_size_mm, voxels_per_cell):
    """Voxel size h (mm) and grid counts [nx, ny, nz] for a bounding box."""
    span = np.asarray(bbox_max, dtype=np.float64) - np.asarray(bbox_min, dtype=np.float64)
    h = cell_size_mm / voxels_per_cell
    return h, np.ceil(span / h).astype(int) + 3


def max_voxels_per_cell(bbox_min, bbox_max, cell_size_mm, max_voxels=MAX_VOXELS):
    """Highest voxels-per-cell (even, 8..48) whose grid fits under max_voxels; 0 if none."""
    for res in range(48, 7, -2):
        if int(np.prod(grid_shape(bbox_min, bbox_max, cell_size_mm, res)[1])) <= max_voxels:
            return res
    return 0


def estimate_triangles(bbox_min, bbox_max, cell_size_mm, voxels_per_cell, kind="sheet"):
    """Rough triangle count: surface area per volume ~ 1/L, triangles per area ~ (res/L)^2.

    Constant measured on a Gyroid sheet (93 x 62 x 76 mm box, 6 mm cells, 20 voxels/cell
    gave 15.2 M triangles). A network has one surface instead of two, so about half.
    """
    span = np.asarray(bbox_max, dtype=np.float64) - np.asarray(bbox_min, dtype=np.float64)
    tris = 18.8 * float(np.prod(span)) * voxels_per_cell ** 2 / cell_size_mm ** 3
    return tris if kind == "sheet" else tris / 2


class Cancelled(Exception):
    """The user stopped the build."""


class GridTooLarge(ValueError):
    pass


def lattice_mesh(surface, kind, t, cell_size_mm, bbox_min, bbox_max,
                 voxels_per_cell=20, tri_vertices=None, max_voxels=MAX_VOXELS,
                 skin_mm=0.0, skin_slabs=None, skin_near=None, should_stop=None):
    """Return (verts_mm, faces) of the lattice, clipped to the body if tri_vertices given.

    skin_mm > 0 adds a solid outer shell of that thickness, joined to the lattice (needs
    tri_vertices). skin_slabs = [(axis, lo mm, hi mm)] limits the shell to where the
    coordinate along that axis lies in [lo, hi]; None = shell everywhere.
    skin_near = (points (N, 3) mm, reach mm) limits the shell to within `reach` of those
    points instead (points on the clamped faces, whatever their shape).
    should_stop: optional function; when it returns True the build stops with Cancelled.
    """
    def check():
        if should_stop is not None and should_stop():
            raise Cancelled()
    from skimage.measure import marching_cubes

    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    h, counts = grid_shape(bbox_min, bbox_max, cell_size_mm, voxels_per_cell)
    if int(np.prod(counts)) > max_voxels:
        fit = max_voxels_per_cell(bbox_min, bbox_max, cell_size_mm, max_voxels)
        hint = (f"set Voxels per cell to {fit} or less" if fit
                else "use a larger cell size")
        raise GridTooLarge(
            f"The grid would be {counts[0]} x {counts[1]} x {counts[2]} "
            f"({np.prod(counts) / 1e6:.1f} million points); the limit is "
            f"{max_voxels / 1e6:.0f} million. To fix it, {hint}.")
    xs, ys, zs = (bbox_min[d] - h + h * np.arange(counts[d]) for d in range(3))
    k = TWO_PI / cell_size_mm
    # Broadcast 1-D axes instead of building three full 3-D coordinate grids (much less memory).
    X = (k * xs).astype(np.float32)[:, None, None]
    Y = (k * ys).astype(np.float32)[None, :, None]
    Z = (k * zs).astype(np.float32)[None, None, :]
    f = np.broadcast_to(surface(X, Y, Z), (len(xs), len(ys), len(zs)))
    field = material_field(f, kind, np.float32(t)).astype(np.float32, copy=False)
    del f

    check()
    if tri_vertices is not None:
        inside = _smooth(inside_mask(tri_vertices, xs, ys, zs).astype(np.float32))
        body_field = (0.5 - inside) * 4.0     # < 0 inside the body
        field = np.maximum(field, body_field)
        if skin_mm > 0:
            from scipy.ndimage import distance_transform_edt
            # depth below the body surface (mm): voxel-centre distance minus half a voxel
            depth = distance_transform_edt(inside > 0.5).astype(np.float32) * h - h / 2
            skin = (depth - skin_mm) * k                      # < 0 inside the shell
            del depth
            if skin_near is not None:
                points, reach = skin_near
                seeds = np.ones(field.shape, dtype=bool)
                index = [np.clip(np.round((points[:, d] - axis[0]) / h).astype(int), 0, len(axis) - 1)
                         for d, axis in enumerate((xs, ys, zs))]
                seeds[tuple(index)] = False
                away = distance_transform_edt(seeds).astype(np.float32) * h      # mm from the clamp
                skin = np.maximum(skin, (away - reach) * k)
                del away, seeds
            if skin_slabs is not None:
                where = np.full(field.shape, np.inf, dtype=np.float32)
                axes = (xs, ys, zs)
                for axis, lo, hi in skin_slabs:
                    c = axes[axis]
                    slab = (np.maximum(lo - c, c - hi) * k).astype(np.float32)
                    shape = [1, 1, 1]
                    shape[axis] = -1
                    where = np.minimum(where, slab.reshape(shape))
                skin = np.maximum(skin, where)
            field = np.minimum(field, np.maximum(skin, body_field))

    check()
    # Close the grid edges so the mesh is watertight.
    field[[0, -1], :, :] = 1.0
    field[:, [0, -1], :] = 1.0
    field[:, :, [0, -1]] = 1.0
    field[field == 0.0] = 1e-6                            # exact zeros at grid nodes leave cracks
    # Winding chosen so triangles face outward (positive signed volume; checked by a test).
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(h, h, h),
                                        gradient_direction="descent")
    check()
    verts += np.array([xs[0], ys[0], zs[0]])
    verts, faces = remove_crumbs(verts, faces)
    return verts.astype(np.float32), faces.astype(np.int32)


def remove_crumbs(verts, faces, smallest=0.002):
    """Drop tiny disconnected pieces (and tiny sealed bubbles) from a mesh.

    Where the part's surface cuts through cells it can leave loose fragments that are not
    attached to anything; they would print as junk. A piece is dropped when its volume is
    under `smallest` (0.2%) of the largest piece.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(verts)
    graph = coo_matrix((np.ones(2 * len(faces), dtype=np.int8),
                        (np.r_[faces[:, 0], faces[:, 1]], np.r_[faces[:, 1], faces[:, 2]])),
                       shape=(n, n))
    count, label = connected_components(graph, directed=False)
    if count <= 1:
        return verts, faces
    face_label = label[faces[:, 0]]
    a = verts[faces[:, 0]].astype(np.float64)
    b = verts[faces[:, 1]].astype(np.float64)
    c = verts[faces[:, 2]].astype(np.float64)
    volume = np.bincount(face_label, weights=np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0,
                         minlength=count)
    keep_piece = np.abs(volume) >= smallest * np.abs(volume).max()
    if keep_piece.all():
        return verts, faces
    faces = faces[keep_piece[face_label]]
    used = np.zeros(n, dtype=bool)
    used[faces.ravel()] = True
    renumber = np.cumsum(used) - 1
    return verts[used], renumber[faces]


# ---------------------------------------------------------------------------
# 5. Phase 2: test blocks for FEA and physical compression tests.
# ---------------------------------------------------------------------------
def test_block_mesh(surface, kind, t, cell_size_mm, n_cells=3, plate_mm=1.0, voxels_per_cell=16):
    """n x n x n cells of lattice with flat cut sides, plus solid plates on top and bottom.

    The plates give the FEA (and the testing machine) flat faces to fix and load.
    Lattice occupies z in [0, H]; plates occupy [-plate, 0] and [H, H + plate].
    Returns (verts_mm, faces, info) where info holds the dimensions the fit needs.
    """
    from skimage.measure import marching_cubes

    side = n_cells * cell_size_mm
    h = cell_size_mm / voxels_per_cell
    # Start half a voxel off so the flat faces never land exactly on grid points
    # (values of exactly 0 at grid nodes make marching cubes leave cracks).
    lo = np.array([0.0, 0.0, -plate_mm]) - 2.5 * h
    hi = np.array([side, side, side + plate_mm]) + 2 * h
    counts = np.ceil((hi - lo) / h).astype(int) + 1
    xs, ys, zs = (lo[d] + h * np.arange(counts[d]) for d in range(3))
    k = TWO_PI / cell_size_mm
    X = xs[:, None, None].astype(np.float32)
    Y = ys[None, :, None].astype(np.float32)
    Z = zs[None, None, :].astype(np.float32)

    lattice = material_field(np.broadcast_to(surface(k * X, k * Y, k * Z),
                                             (len(xs), len(ys), len(zs))), kind, np.float32(t))
    # Distance-like fields (scaled by k so they are comparable to the TPMS field); < 0 inside.
    in_xy = np.maximum(np.maximum(-X, X - side), np.maximum(-Y, Y - side)) * k
    lattice_box = np.maximum(in_xy, np.maximum(-Z, Z - side) * k)
    plate_bot = np.maximum(in_xy, np.maximum(-plate_mm - Z, Z) * k)
    plate_top = np.maximum(in_xy, np.maximum(side - Z, Z - side - plate_mm) * k)
    field = np.maximum(lattice, lattice_box)
    if plate_mm > 0:
        field = np.minimum(field, np.minimum(plate_bot, plate_top))
    field = np.ascontiguousarray(field, dtype=np.float32)
    field[field == 0.0] = 1e-6                            # same reason: no exact zeros

    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(h, h, h),
                                        gradient_direction="descent")
    verts += lo
    info = {"side_mm": side, "lattice_height_mm": side, "plate_mm": plate_mm,
            "area_mm2": side * side, "voxels_per_cell": voxels_per_cell}
    return verts.astype(np.float32), faces.astype(np.int32), info


def mesh_volume(verts, faces):
    """Enclosed volume (mm^3) of a closed, outward-facing triangle mesh."""
    a = verts[faces[:, 0]].astype(np.float64)
    b = verts[faces[:, 1]].astype(np.float64)
    c = verts[faces[:, 2]].astype(np.float64)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_block_checked(surface, kind, t, target_density, cell_size_mm, n_cells=3, plate_mm=1.0,
                       res_start=16, tol=0.03, res_max=64):
    """Test block whose resolution is raised until thin walls stop losing material.

    Walls narrower than a voxel come out full of holes, which would make FEA stiffness
    far too low. Holes only ever REMOVE material, so the mesh is compared with a precise
    density for this exact threshold and accepted once it is no more than tol below it.
    info gains measured_density (from the mesh: what the FEA sees), mesh_loss and
    density_error (measured vs the requested target).
    """
    reference = relative_density(surface, kind, t, n=128)
    res = res_start
    while True:
        verts, faces, info = test_block_mesh(surface, kind, t, cell_size_mm, n_cells, plate_mm, res)
        lattice_vol = mesh_volume(verts, faces) - 2.0 * plate_mm * info["area_mm2"]
        measured = lattice_vol / info["side_mm"] ** 3
        loss = 1.0 - measured / reference
        if loss <= tol or res >= res_max:
            info.update(measured_density=measured, mesh_loss=loss,
                        density_error=measured / target_density - 1.0)
            return verts, faces, info
        res += 8
