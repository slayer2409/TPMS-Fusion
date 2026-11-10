"""Phase 2, step 3 (automated): run periodic FEA on every sample in results.csv.

Run from the TPMSDesigner folder with the test environment active:
    source .venv/bin/activate
    python run_fea.py                         # every row of samples/results.csv not yet done
    python run_fea.py --check-convergence     # also re-runs the first sample at 1.5x resolution
    python run_fea.py --force                 # redo rows that already have results

For each row it analyses ONE unit cell with periodic boundary conditions (the lattice
repeated forever: no edge effects), writes the results into the fea_* columns and saves
after every row, so stopping and restarting loses nothing. Then run fit_properties.py.
"""
import argparse
import csv
import json
import os
import time

import fea_homogenize as fh
import tpms_core as tc

HERE = os.path.dirname(os.path.abspath(__file__))
FEA_COLUMNS = ["fea_density", "fea_E_rel", "fea_E_MPa", "fea_E_diag_rel", "fea_G_rel",
               "fea_zener", "fea_voxels", "fea_seconds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join("samples", "results.csv"))
    ap.add_argument("--material", default="PLA")
    ap.add_argument("--res", type=int, default=None,
                    help="voxels per cell for every sample (default: chosen from wall thickness)")
    ap.add_argument("--force", action="store_true", help="recompute rows that already have results")
    ap.add_argument("--check-convergence", action="store_true",
                    help="re-run the first sample at 1.5x resolution and report the change")
    args = ap.parse_args()

    with open(os.path.join(HERE, "materials.json")) as fh_:
        materials = json.load(fh_)
    if args.material not in materials:
        raise SystemExit(f"Unknown material '{args.material}'. Add it to materials.json.")
    mat = materials[args.material]
    E_s, nu = float(mat["E_MPa"]), float(mat.get("poisson", 0.35))

    with open(args.results, newline="") as fh_:
        reader = csv.DictReader(fh_)
        columns = list(reader.fieldnames)
        rows = list(reader)
    columns += [c for c in FEA_COLUMNS if c not in columns]

    def save():
        tmp = args.results + ".tmp"
        with open(tmp, "w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, args.results)                       # never leaves a half-written file

    # Also re-run rows from before the diagonal stiffness was recorded.
    todo = [r for r in rows if args.force or not r.get("fea_E_rel") or not r.get("fea_E_diag_rel")]
    print(f"Material {args.material}: Es = {E_s:,.0f} MPa, nu = {nu}. "
          f"{len(todo)} of {len(rows)} samples to run.\n")
    start = time.time()
    for i, row in enumerate(todo, 1):
        topo, kind, t = row["topology"], row["kind"], float(row["threshold_t"])
        surface = tc.get_surface(topo)
        cubic = topo in tc.SURFACES                          # built-ins are cubic-symmetric
        res = fh.cell_stiffness(surface, kind, t, nu=nu, res=args.res, cubic=cubic)
        row.update({
            "fea_density": round(res["density"], 5),
            "fea_E_rel": f"{res['E_mean']:.6g}",
            "fea_E_MPa": round(res["E_mean"] * E_s, 2),
            "fea_E_diag_rel": f"{res['E_diag']:.6g}",
            "fea_G_rel": f"{res['G'].mean():.6g}",
            "fea_zener": round(res["zener"], 4),
            "fea_voxels": res["voxels"],
            "fea_seconds": res["seconds"],
        })
        save()
        print(f"[{i}/{len(todo)}] {row['sample']:<20} density {res['density']:.3f}  "
              f"E*/Es {res['E_mean']:.4f}  E* {res['E_mean'] * E_s:7.1f} MPa  "
              f"diagonal/axis {res['E_diag'] / res['E_mean']:.2f}  "
              f"({res['voxels']}^3 voxels, {res['seconds']:.0f} s)")

        if args.check_convergence and i == 1:
            fine = int(round(res["voxels"] * 1.5))
            res2 = fh.cell_stiffness(surface, kind, t, nu=nu, res=fine, cubic=cubic)
            change = 100 * (res2["E_mean"] / res["E_mean"] - 1)
            verdict = "converged" if abs(change) < 2 else "NOT converged: rerun with a larger --res"
            print(f"      convergence check at {fine}^3 voxels: E*/Es {res2['E_mean']:.4f} "
                  f"({change:+.2f}%), {verdict}  ({res2['seconds']:.0f} s)")

    print(f"\nDone in {time.time() - start:.0f} s. Results saved in {args.results}. "
          "Next: python fit_properties.py")


if __name__ == "__main__":
    main()
