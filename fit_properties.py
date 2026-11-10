"""Phase 2, step 4: fit the Gibson-Ashby law  E*/Es = C * density^n  from your FEA results.

Run from the TPMSDesigner folder with the test environment active:
    source .venv/bin/activate
    python fit_properties.py                                   # samples/results.csv, PLA
    python fit_properties.py --results samples/results.csv --material PLA

Uses each row's automated FEA result (fea_* columns from run_fea.py) or, if a row has
none, a manual compression result (displacement_mm and reaction_force_N). For each
topology + kind (needs 3 or more densities) it writes C, n and R^2 to properties.json
and draws fits.png. Other materials already in properties.json are kept.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

import tpms_core as tc

HERE = os.path.dirname(os.path.abspath(__file__))


def stiffness_from_row(row, E_s):
    """Effective modulus E* (MPa) of the lattice from one compression run.

    The applied displacement compresses the two solid end plates as well as the lattice;
    their (small) share is removed so the strain is the lattice's own.
    """
    force = abs(float(row["reaction_force_N"]))
    disp = abs(float(row["displacement_mm"]))
    area = float(row["area_mm2"])
    height = float(row["lattice_height_mm"])
    plate = float(row.get("plate_mm") or 0.0)
    stress = force / area                                  # N/mm^2 = MPa
    lattice_disp = disp - 2.0 * plate * stress / E_s
    if lattice_disp <= 0:
        raise ValueError(f"{row['sample']}: displacement too small for this force; check the units")
    return stress / (lattice_disp / height)


def fit_power_law(density, rel_modulus):
    x, y = np.log(density), np.log(rel_modulus)
    n, ln_c = np.polyfit(x, y, 1)
    pred = ln_c + n * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return math.exp(ln_c), float(n), r2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join("samples", "results.csv"))
    ap.add_argument("--material", default="PLA")
    ap.add_argument("--out", default="properties.json")
    ap.add_argument("--plot", default="fits.png")
    ap.add_argument("--source", choices=["auto", "fea", "compression"], default="auto",
                    help="auto: FEA columns where present, else compression columns")
    args = ap.parse_args()

    with open(os.path.join(HERE, "materials.json")) as fh:
        materials = json.load(fh)
    if args.material not in materials:
        raise SystemExit(f"Unknown material '{args.material}'. Add it to materials.json.")
    mat = materials[args.material]
    E_s = float(mat["E_MPa"])

    groups = defaultdict(list)
    methods = defaultdict(set)
    diag_ratios = defaultdict(list)
    extra = defaultdict(lambda: defaultdict(list))       # shear and diagonal laws, for Phase 3
    with open(args.results, newline="") as fh:
        for row in csv.DictReader(fh):
            key = f"{row['topology']}|{row['kind']}"
            if row.get("fea_E_rel") and args.source in ("auto", "fea"):
                dens, rel = float(row["fea_density"]), float(row["fea_E_rel"])
                methods[key].add("periodic unit-cell FEA")
            elif (row.get("displacement_mm") and row.get("reaction_force_N")
                  and args.source in ("auto", "compression")):
                dens, rel = float(row["actual_density"]), stiffness_from_row(row, E_s) / E_s
                methods[key].add("3x3x3 compression, solid end plates")
            else:
                continue
            if rel < 1e-4:                                  # no load path: solid fell apart
                print(f"  skipping {row['sample']}: stiffness ~0, the lattice falls apart "
                      "into separate pieces at this density")
                continue
            groups[key].append((dens, rel, row["sample"], rel * E_s))
            if row.get("fea_E_diag_rel"):
                diag_ratios[key].append(float(row["fea_E_diag_rel"]) / rel)
                extra[key]["E_diag"].append((dens, float(row["fea_E_diag_rel"])))
            if row.get("fea_G_rel"):
                extra[key]["G"].append((dens, float(row["fea_G_rel"])))

    if not groups:
        raise SystemExit("No results yet: run run_fea.py, or fill in displacement_mm and "
                         "reaction_force_N from a manual FEA.")

    fits = {}
    print(f"Material: {args.material}, Es = {E_s:,.0f} MPa\n")
    for key, pts in sorted(groups.items()):
        pts.sort()
        for dens, rel, name, E_star in pts:
            print(f"  {name:<24} density {dens:.3f}   E* = {E_star:8.1f} MPa   E*/Es = {rel:.4f}")
        if len(pts) < 3:
            print(f"  {key}: only {len(pts)} result(s); need 3 or more to fit.\n")
            continue
        d = np.array([p[0] for p in pts])
        r = np.array([p[1] for p in pts])
        C, n, r2 = fit_power_law(d, r)
        fits[key] = {"C": round(C, 5), "n": round(n, 4), "r2": round(r2, 5),
                     "density_min": float(d.min()), "density_max": float(d.max()),
                     "samples": len(pts), "method": " + ".join(sorted(methods[key]))}
        if diag_ratios[key]:
            # stiffness loaded diagonally (45 deg to the cell axes) / along the axes
            ratios = diag_ratios[key]
            fits[key]["diag_over_axis"] = round(float(np.median(ratios)), 3)
            fits[key]["diag_over_axis_range"] = [round(min(ratios), 3), round(max(ratios), 3)]
        for name, pts2 in extra[key].items():
            # Same power law for the shear modulus G and the diagonal modulus E_111; together
            # with E they give the full cubic stiffness matrix at any density (Phase 3 modal).
            if len(pts2) >= 3:
                c2, n2, r22 = fit_power_law(np.array([q[0] for q in pts2]),
                                            np.array([q[1] for q in pts2]))
                fits[key][name] = {"C": round(c2, 5), "n": round(n2, 4), "r2": round(r22, 5)}
        flags = []
        if r2 < 0.98:
            flags.append("R^2 below 0.98: check the mesh of the lowest-density sample first")
        topo, kind = key.split("|")
        near_limit = (topo, kind) in tc.MIN_CONNECTED_DENSITY
        if not 0.8 <= n <= 3.0 and near_limit:
            flags.append(f"n = {n:.1f} is steep because {topo} {kind} falls apart at about "
                         f"{tc.MIN_CONNECTED_DENSITY[(topo, kind)] * 100:.0f}% density and stiffness "
                         "rises fast just above that; trust this fit only inside its tested range")
        elif not 0.8 <= n <= 3.0:
            flags.append("n outside 0.8-3, unusual for lattices: check units and boundary conditions")
        print(f"  {key}:  C = {C:.4f}   n = {n:.3f}   R^2 = {r2:.4f}"
              + (f"   diagonal/axis = {fits[key]['diag_over_axis']:.2f}" if "diag_over_axis" in fits[key] else ""))
        for f in flags:
            print(f"    WARNING: {f}")
        print()

    store = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            store = json.load(fh)
    # Merge: fits for topologies not in this results file are kept, not wiped.
    old_fits = store.get("materials", {}).get(args.material, {}).get("fits", {})
    merged = {**old_fits, **fits}
    store.setdefault("materials", {})[args.material] = {**mat, "fits": merged}
    with open(args.out, "w") as fh:
        json.dump(store, fh, indent=2)
    kept = len(merged) - len(fits)
    print(f"Saved {len(fits)} new fit(s) for {args.material} to {args.out}"
          + (f"; kept {kept} earlier fit(s)" if kept else ""))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(Install matplotlib to also get the plot: pip install matplotlib)")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for i, (key, pts) in enumerate(sorted(groups.items())):
        colour = f"C{i}"
        d = np.array([p[0] for p in pts])
        r = np.array([p[1] for p in pts])
        ax.scatter(d, r, color=colour, zorder=3)
        if key in fits:
            f = fits[key]
            xs = np.linspace(d.min(), d.max(), 50)
            ax.plot(xs, f["C"] * xs ** f["n"], color=colour,
                    label=f"{key.replace('|', ' ')}: C={f['C']:.3f}, n={f['n']:.2f}, R²={f['r2']:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Relative density")
    ax.set_ylabel("E* / Es")
    ax.set_title(f"Gibson–Ashby fits, {args.material}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.plot)
    print(f"Plot saved to {args.plot}")


if __name__ == "__main__":
    main()
