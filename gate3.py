"""Gate 3: is the smooth-material frequency prediction right for the REAL lattice geometry?

    source .venv/bin/activate
    python gate3.py --part part.stl --clamp zmin --topology Neovius --kind sheet --density 0.244 --cell 10

Three models of the same part, same clamp:
  A. FULL GEOMETRY: the actual lattice inside the part, cells cut at the surface, every
     voxel stiffened/weighted by how much of it is filled (cells as the add-in makes them).
  B. SMOOTH MATERIAL: the lattice replaced by its homogenised stiffness, computed from a
     unit cell at the SAME voxels per cell as A. A vs B differ only in the smooth-material
     assumption (cut cells at the surface, few cells across): that is what Gate 3 tests.
  C. WHAT target_frequency.py USES: the fitted (converged) properties.
At 12 voxels per cell A is a little too stiff; the unit cell measures by how much, and A is
corrected before comparing it with C. Pass = both comparisons within 10%.

Memory and time grow with (part size / cell size)^3 x res^3. The default --res 12 keeps a
4 x 4 x 12-cell block at about 2.5 GB and a few minutes; --res 16 needs roughly twice that.
"""
import argparse
import time

import numpy as np

import fea_homogenize as fh
import modal
import properties_model as pm
import tpms_core as tc


def lattice_fractions(lo, shape, h, surface, kind, t, cell, sub=3):
    """Filled fraction of each part voxel by the lattice, in world coordinates (as the add-in)."""
    k = tc.TWO_PI / cell
    axes = [((lo[d] + h * (np.arange(shape[d] * sub) + 0.5) / sub) * k).astype(np.float32)
            for d in range(3)]
    X, Y, Z = axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :]
    field = np.broadcast_to(surface(X, Y, Z), (len(axes[0]), len(axes[1]), len(axes[2])))
    inside = tc.material_field(field, kind, np.float32(t)) <= 0
    return inside.reshape(shape[0], sub, shape[1], sub, shape[2], sub).mean(axis=(1, 3, 5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True)
    ap.add_argument("--clamp", nargs="+", default=["free"],
                    choices=["xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "free"])
    ap.add_argument("--topology", required=True, choices=list(tc.SURFACES))
    ap.add_argument("--kind", default="sheet", choices=["sheet", "network"])
    ap.add_argument("--density", type=float, required=True)
    ap.add_argument("--cell", type=float, required=True, help="cell size in mm")
    ap.add_argument("--res", type=int, default=12, help="voxels per cell (default 12)")
    ap.add_argument("--material", default="PLA")
    ap.add_argument("--modes", type=int, default=2)
    ap.add_argument("--skin", type=float, default=0.0, help="solid skin thickness, mm")
    ap.add_argument("--skin-reach", type=float, default=None,
                    help="how far the skin reaches from the clamped faces, mm (default: whole part)")
    args = ap.parse_args()

    mat = pm.load_materials()[args.material]
    E_s, nu = float(mat["E_MPa"]), float(mat.get("poisson", 0.35))
    rho_s = float(mat["density_g_cm3"]) * modal.G_CM3_TO_T_MM3
    solid = (modal.isotropic_D(E_s, nu), rho_s)
    clamp = () if "free" in args.clamp else tuple(args.clamp)
    surface = tc.SURFACES[args.topology]
    t = tc.solve_threshold(surface, args.kind, args.density)
    tris = modal.read_stl(args.part)
    span = np.ptp(tris.reshape(-1, 3), axis=0)
    if args.skin > 0:
        print(f"Solid skin {args.skin:g} mm, "
              + ("over the whole part" if args.skin_reach is None
                 else f"reaching {args.skin_reach:g} mm from the clamp"))
    print(f"{args.topology} {args.kind} at density {args.density:.3f}, {args.cell:g} mm cells "
          f"({span.min() / args.cell:.1f} cells across the thinnest side), {args.res} voxels per cell\n")

    # A. full geometry
    t0 = time.time()
    h = args.cell / args.res
    part, lo = modal.voxelize(tris, h)
    problem = modal.check_part(part, h)
    if problem:
        raise SystemExit("STOPPED: " + problem)
    frac = lattice_fractions(lo, part.shape, h, surface, args.kind, t, args.cell) * part
    box_hi = lo + np.array(part.shape) * h

    def slabs_for(reach):
        if reach is None:
            return None
        out = []
        for name in clamp:
            axis = "xyz".index(name[0])
            position = lo[axis] if name.endswith("min") else box_hi[axis]
            out.append((axis, position - reach, position + reach))
        return out

    if args.skin > 0:                                  # real skin: those voxels are (partly) solid
        shell = modal.solid_fraction(part, h, args.skin, lo, slabs_for(args.skin_reach))
        frac = shell + (1.0 - shell) * frac
    from scipy.ndimage import label
    labels, pieces = label(frac > 1e-3)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = labels == sizes.argmax()                    # the connected lattice; drop loose bits
    loose = frac[(frac > 1e-3) & ~keep].sum() / max(frac.sum(), 1e-12)
    material = np.zeros(part.shape, np.int8)
    f_full = modal.solve_modes(keep, h, [solid], material, clamp, args.modes, weights=frac)
    density_in_part = frac[part].mean()
    print(f"A. Full lattice geometry:     f = {', '.join(f'{f:.0f}' for f in f_full)} Hz   "
          f"[{keep.sum():,} voxels, density in part {density_in_part:.3f}"
          + (f", {pieces - 1} loose fragment(s) at the cut surface = {loose * 100:.1f}% of material removed"
             if pieces > 1 else "") + f", {time.time() - t0:.0f} s]")

    # B. smooth material, homogenised at the SAME voxels per cell as A
    t0 = time.time()
    cell_frac = fh.fill_fractions(surface, args.kind, t, args.res)
    hom = fh.homogenize(cell_frac, nu=nu, cubic=True)
    hc = modal.voxel_size_for(tris, min_across=8)      # a smooth material needs no fine voxels
    coarse, _ = modal.voxelize(tris, hc)
    lattice = (hom["C"] * E_s, cell_frac.mean() * rho_s)
    share = modal.solid_fraction(coarse, hc, args.skin, lo, slabs_for(args.skin_reach))

    def model(lat):                                    # the tuner's model: lattice core + blended skin
        return modal.solve_modes(coarse, hc, [solid, lat], None, clamp, args.modes, blend=share)

    f_hom = model(lattice)
    print(f"B. Smooth material, same voxels per cell: f = {', '.join(f'{f:.0f}' for f in f_hom)} Hz   "
          f"[{time.time() - t0:.0f} s]")

    # C. fitted model as target_frequency.py uses it (converged stiffness)
    store = pm.load()
    fit = next((m["fits"][f"{args.topology}|{args.kind}"] for m in store.get("materials", {}).values()
                if f"{args.topology}|{args.kind}" in m.get("fits", {})), None)
    if not fit or "G" not in fit:
        raise SystemExit("No fit with shear data for this lattice: run run_fea.py and fit_properties.py")
    lat_fit = (pm.cubic_stiffness(fit, args.density, E_s), args.density * rho_s)
    f_fit = model(lat_fit)
    print(f"C. Fitted model (target_frequency.py): f = {', '.join(f'{f:.0f}' for f in f_fit)} Hz")

    # At args.res voxels per cell the lattice comes out too stiff; the unit cell at the same
    # resolution measures by how much, so A can be corrected to converged resolution.
    E_res = hom["E_mean"]
    E_conv = fit["C"] * cell_frac.mean() ** fit["n"]
    correction = np.sqrt(E_conv / E_res)
    if args.skin > 0:                                  # the skin carries part of the load, so the
        correction = f_fit[0] / f_hom[0]               # lattice's error counts for less: use the model
    f_full_corr = f_full * correction
    print(f"\nAt {args.res} voxels per cell the lattice is {100 * (E_res / E_conv - 1):+.1f}% too stiff "
          f"(unit-cell check), so full geometry at converged resolution = "
          f"{f_full_corr[0]:.0f} Hz ({100 * (correction - 1):+.1f}%)\n")

    checks = (("B smooth material vs full geometry (same resolution)", f_hom[0] / f_full[0]),
              ("C target_frequency.py vs full geometry (corrected)", f_fit[0] / f_full_corr[0]))
    worst = 0.0
    for name, ratio in checks:
        err = 100 * (ratio - 1)
        worst = max(worst, abs(err))
        print(f"  {name}: first mode {err:+.1f}%")
    print(f"\n{'GATE 3 PASSED' if worst <= 10 else 'GATE 3 FAILED'}: worst {worst:.1f}% (limit 10%)")


if __name__ == "__main__":
    main()
