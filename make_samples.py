"""Phase 2, step 1: generate test blocks for FEA (and printing), plus a results sheet.

Run from the TPMSDesigner folder with the test environment active:
    source .venv/bin/activate
    python make_samples.py                                  # defaults below
    python make_samples.py --topologies Gyroid Diamond Primitive --kinds sheet network

Writes into samples/:
    Gyroid_sheet_d10.stl, ...      one 3x3x3-cell block per topology/kind/density
    results.csv                    one row per block; fill in the two FEA columns
"""
import argparse
import csv
import os

import tpms_core as tc
from stl_writer import write_binary_stl

RESULT_COLUMNS = [
    "sample", "topology", "kind", "target_density", "actual_density", "density_error_pct",
    "threshold_t", "cell_mm", "n_cells", "lattice_height_mm", "plate_mm", "area_mm2", "wall_mm",
    "voxels_per_cell", "triangles", "displacement_mm", "reaction_force_N",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topologies", nargs="+", default=["Gyroid", "Diamond"], choices=list(tc.SURFACES))
    ap.add_argument("--kinds", nargs="+", default=["sheet"], choices=["sheet", "network"])
    ap.add_argument("--densities", nargs="+", type=float, default=[0.15, 0.20, 0.25, 0.30, 0.40])
    ap.add_argument("--cell", type=float, default=10.0, help="cell size in mm (default 10)")
    ap.add_argument("--cells", type=int, default=3, help="cells per side (default 3)")
    ap.add_argument("--plate", type=float, default=1.0, help="end plate thickness in mm (default 1)")
    ap.add_argument("--res", type=int, default=16,
                    help="starting voxels per cell; raised automatically for thin walls (default 16)")
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for topo in args.topologies:
        surface = tc.SURFACES[topo]
        for kind in args.kinds:
            for d in args.densities:
                t = tc.solve_threshold(surface, kind, d)
                verts, faces, info = tc.test_block_checked(
                    surface, kind, t, d, args.cell, args.cells, args.plate, res_start=args.res)
                name = f"{topo}_{kind}_d{round(d * 100):02d}"
                write_binary_stl(os.path.join(args.out, name + ".stl"), verts, faces)
                wall = tc.wall_thickness_mm(surface, t, args.cell) if kind == "sheet" else ""
                err = 100 * info["density_error"]
                rows.append({
                    "sample": name, "topology": topo, "kind": kind, "target_density": d,
                    # measured from the mesh itself, so it matches the geometry the FEA sees
                    "actual_density": round(info["measured_density"], 4),
                    "density_error_pct": round(err, 2), "threshold_t": round(t, 5),
                    "cell_mm": args.cell, "n_cells": args.cells,
                    "lattice_height_mm": info["lattice_height_mm"], "plate_mm": args.plate,
                    "area_mm2": info["area_mm2"], "wall_mm": round(wall, 3) if wall != "" else "",
                    "voxels_per_cell": info["voxels_per_cell"], "triangles": len(faces),
                    "displacement_mm": "", "reaction_force_N": "",
                })
                print(f"{name}: density {info['measured_density']:.3f} ({err:+.1f}%), "
                      f"{info['voxels_per_cell']} voxels/cell, {len(faces):,} triangles"
                      + (f", wall {wall:.2f} mm" if wall != "" else ""))
                if info["mesh_loss"] > 0.03:
                    print("   WARNING: walls too thin to mesh without holes; drop this density "
                          "or use a larger --cell")

    path = os.path.join(args.out, "results.csv")
    if os.path.exists(path):
        path = os.path.join(args.out, "results_new.csv")      # never overwrite FEA results
        print(f"\nresults.csv already exists, so the new sheet is {path}")
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} blocks written to {args.out}/. After each FEA run, fill in "
          "displacement_mm and reaction_force_N in results.csv.")


if __name__ == "__main__":
    main()
