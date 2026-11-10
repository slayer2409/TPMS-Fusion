"""Gate 2: does "Set by: Stiffness" actually deliver the stiffness you ask for?

For each target E*, this does exactly what the Fusion dialog does (fit -> density ->
threshold), then runs a FRESH periodic FEA on that geometry and compares.

    source .venv/bin/activate
    python check_target.py                                   # Gyroid + Diamond sheet, 4 targets each
    python check_target.py --topologies Gyroid --targets 200 350 500 --material PLA

Pass = every result within --tolerance (default 10%) of its target.
"""
import argparse

import fea_homogenize as fh
import properties_model as pm
import tpms_core as tc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--material", default="PLA")
    ap.add_argument("--topologies", nargs="+", default=["Gyroid", "Diamond"], choices=list(tc.SURFACES))
    ap.add_argument("--kind", default="sheet", choices=["sheet", "network"])
    ap.add_argument("--targets", nargs="+", type=float, default=None,
                    help="target E* in MPa (default: 4 evenly spread across each fit's tested range)")
    ap.add_argument("--tolerance", type=float, default=10.0, help="pass limit in percent")
    args = ap.parse_args()

    store = pm.load()
    mat = store.get("materials", {}).get(args.material)
    if not mat:
        raise SystemExit(f"No fits for {args.material} in properties.json: run fit_properties.py first.")
    E_s, nu = float(mat["E_MPa"]), float(mat.get("poisson", 0.35))

    worst, failures = 0.0, 0
    print(f"{'topology':<10}{'target MPa':>11}{'density':>9}{'FEA MPa':>9}{'error':>8}   result")
    for topo in args.topologies:
        fit = pm.fit_for(store, args.material, topo, args.kind)
        if not fit:
            print(f"{topo:<10} no fit for {topo} {args.kind}: skipped")
            continue
        targets = args.targets or [
            fit["C"] * E_s * d ** fit["n"]
            for d in (fit["density_min"] + f * (fit["density_max"] - fit["density_min"])
                      for f in (0.1, 0.4, 0.6, 0.9))]
        surface = tc.SURFACES[topo]
        for target in targets:
            density, _, warnings = pm.density_for_target(store, args.material, topo, args.kind, target)
            if density is None:
                print(f"{topo:<10}{target:>11.0f}   {warnings[0]}")
                continue
            t = tc.solve_threshold(surface, args.kind, density)
            res = fh.cell_stiffness(surface, args.kind, t, nu=nu, cubic=True)
            got = res["E_mean"] * E_s
            err = 100 * (got / target - 1)
            ok = abs(err) <= args.tolerance
            worst = max(worst, abs(err))
            failures += not ok
            note = " (extrapolated)" if warnings else ""
            print(f"{topo:<10}{target:>11.0f}{density:>9.3f}{got:>9.0f}{err:>+7.1f}%   "
                  f"{'pass' if ok else 'FAIL'}{note}")
    print(f"\nWorst error {worst:.1f}% (limit {args.tolerance:.0f}%): "
          f"{'GATE 2 PASSED' if failures == 0 else f'{failures} target(s) failed'}")


if __name__ == "__main__":
    main()
