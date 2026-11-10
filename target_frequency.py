"""Phase 3: which lattice gives your part the natural frequency you want, at the lowest mass?

1. In Fusion, right-click the body > Save As Mesh > STL, units millimetres.
2. Run (test environment active):
     python target_frequency.py --part bracket.stl --clamp xmin --target 900
     python target_frequency.py --part plate.stl --clamp zmin --target 400 --skins 0 1 2 --cell 6

   --clamp   faces of the part's bounding box that are held fixed: xmin xmax ymin ymax zmin
             zmax (several allowed), or "free" for an unsupported part
   --skins   solid outer skin thicknesses to try, in mm (0 = lattice right to the surface)
   --cell    lattice cell size in mm (only used to warn if cells are too big for the part)

For the solid part and for every lattice with a fit (each skin), the first natural frequency
is computed at the low, middle and high end of the tested density range; the density that
hits --target is interpolated between them. Options are listed lightest first.
The lattice's X/Y/Z cell axes are aligned with the part's X/Y/Z.
"""
import argparse
import time

import numpy as np

import modal
import properties_model as pm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, help="STL of the part, in mm")
    ap.add_argument("--clamp", nargs="+", default=["free"],
                    choices=["xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "free"])
    ap.add_argument("--target", type=float, default=None, help="target first frequency, Hz")
    ap.add_argument("--material", default="PLA", help="a materials.json entry")
    ap.add_argument("--skins", nargs="+", type=float, default=[0.0])
    ap.add_argument("--cell", type=float, default=None)
    ap.add_argument("--only", nargs="+", default=None, help='e.g. "Gyroid|sheet" "IWP|network"')
    ap.add_argument("--voxels-across", type=int, default=6,
                    help="voxels across the thinnest part dimension (default 6)")
    args = ap.parse_args()

    materials = pm.load_materials()
    if args.material not in materials:
        raise SystemExit(f"Unknown material '{args.material}' (in materials.json: {', '.join(materials)})")
    mat = materials[args.material]
    E_s, nu = float(mat["E_MPa"]), float(mat.get("poisson", 0.35))
    rho_s = float(mat["density_g_cm3"]) * modal.G_CM3_TO_T_MM3
    store = pm.load()
    fits = {}
    for m in store.get("materials", {}).values():
        for key, fit in m.get("fits", {}).items():
            if "G" in fit and "E_diag" in fit and (not args.only or key in args.only):
                fits.setdefault(key, fit)
    if not fits:
        raise SystemExit("No fits with shear/diagonal data: run run_fea.py then fit_properties.py")

    clamp = () if "free" in args.clamp else tuple(args.clamp)
    tris = modal.read_stl(args.part)
    span = np.ptp(tris.reshape(-1, 3), axis=0)
    h0 = modal.voxel_size_for(tris, min_across=args.voxels_across)
    grids = {}

    def grid(skin):
        """Voxel size that fits the skin a whole number of times (skin 0: the default)."""
        h = skin / np.ceil(skin / h0 - 1e-9) if skin > 0 else h0
        if h not in grids:
            mask, _ = modal.voxelize(tris, h)
            problem = modal.check_part(mask, h)
            if problem:
                raise SystemExit("STOPPED: " + problem)
            grids[h] = mask
        return grids[h], h

    mask, h = grid(0.0)
    fill = mask.sum() / mask.size
    print(f"Part {span[0]:.1f} x {span[1]:.1f} x {span[2]:.1f} mm (fills {fill * 100:.0f}% of its box), "
          f"{mask.sum():,} voxels of {h:.2f} mm, "
          f"{args.material} (Es {pm.format_modulus(E_s)}), "
          f"{'free' if not clamp else 'clamped at ' + ', '.join(clamp)}")
    if args.cell and span.min() / args.cell < 3.9:
        print(f"WARNING: only {span.min() / args.cell:.1f} cells across the thinnest side; the "
              "smooth-material model is reliable with about 4 or more. Use smaller cells.")
    elif args.cell and span.min() / args.cell < 6:
        print(f"NOTE: {span.min() / args.cell:.1f} cells across. Cells cut at the surface make the real "
              "part a little softer than predicted. Gate 3 measured this at 4 cells across: Gyroid "
              "sheet up to 10% lower frequency (most in slender parts), Diamond and Neovius sheet "
              "about 2%. Leave that margin, or use more cells across.")

    t0 = time.time()
    solid = (modal.isotropic_D(E_s, nu), rho_s)
    f_solid = modal.part_frequencies(mask, h, solid, fixed_faces=clamp, n_modes=3)
    mass_solid = mask.sum() * h ** 3 * rho_s * 1e6       # tonne -> g
    print(f"\nSolid part: f1 = {f_solid[0]:.0f} Hz (modes {', '.join(f'{f:.0f}' for f in f_solid)} Hz), "
          f"mass {mass_solid:.1f} g   [{time.time() - t0:.1f} s]\n")

    rows = []
    for key, fit in sorted(fits.items()):
        topo, kind = key.split("|")
        lo, hi = fit["density_min"], fit["density_max"]
        densities = [lo, np.sqrt(lo * hi), hi]
        for skin in args.skins:
            m_skin, h_skin = grid(skin)
            skin_frac = modal.skin_mask(m_skin, h_skin, skin).sum() / m_skin.sum()
            f1 = []
            for d in densities:
                lattice = (pm.cubic_stiffness(fit, d, E_s), d * rho_s)
                f1.append(modal.part_frequencies(m_skin, h_skin, solid, lattice, skin, clamp,
                                                 n_modes=1)[0])
            f1 = np.array(f1)
            mass = lambda d, sf=skin_frac: 100 * (sf + (1 - sf) * d)      # % of solid mass
            hit = None
            if args.target and min(f1) <= args.target <= max(f1):
                # frequency vs density is close to a power law: interpolate in log-log
                order = np.argsort(f1)
                hit = float(np.exp(np.interp(np.log(args.target), np.log(f1[order]),
                                             np.log(np.array(densities)[order]))))
            rows.append((key, skin, f1, densities, hit, mass(hit) if hit else None, mass))
            print(f"  {topo:<9} {kind:<7} skin {skin:>3.1f} mm: f1 {f1[0]:6.0f} to {f1[-1]:6.0f} Hz "
                  f"for density {lo:.2f} to {hi:.2f}"
                  + (f"  -> {args.target:.0f} Hz at density {hit:.3f}, mass {mass(hit):.0f}% of solid"
                     if hit else ""))

    if args.target:
        hits = sorted((r for r in rows if r[4]), key=lambda r: r[5])
        print(f"\nTarget {args.target:.0f} Hz:")
        if not hits:
            lo_f = min(r[2].min() for r in rows)
            hi_f = max(r[2].max() for r in rows)
            print(f"  no lattice option reaches it. Reachable: {lo_f:.0f} to {hi_f:.0f} Hz "
                  f"(solid part: {f_solid[0]:.0f} Hz). Try other --skins, or change the part.")
        for i, (key, skin, f1, dens, hit, m, _) in enumerate(hits[:5], 1):
            topo, kind = key.split("|")
            print(f"  {i}. {topo} {kind}, skin {skin:.1f} mm, density {hit:.3f}: "
                  f"mass {m:.0f}% of solid ({m * mass_solid / 100:.1f} g)")
        if hits:
            print("  Lightest first. Check direction warnings in the Fusion dialog before choosing.")
    print(f"\nDone in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
