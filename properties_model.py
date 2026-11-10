"""Phase 2, step 5: turn a target stiffness into a relative density (no Fusion imports).

Reads properties.json written by fit_properties.py:
    {"materials": {"PLA": {"E_MPa": 3000, ..., "fits": {"Gyroid|sheet": {"C":.., "n":.., ...}}}}}
"""
import json
import os

import tpms_core as tc

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "properties.json")


def load(path=DEFAULT_PATH):
    """The properties store, or an empty one if fit_properties.py has not been run yet."""
    if not os.path.exists(path):
        return {"materials": {}}
    with open(path) as fh:
        return json.load(fh)


def materials_with_fits(store):
    return [name for name, m in store.get("materials", {}).items() if m.get("fits")]


def fit_for(store, material, topology, kind):
    """The fitted C, n entry for this material/topology/kind, or None."""
    return store.get("materials", {}).get(material, {}).get("fits", {}).get(f"{topology}|{kind}")


def density_for_target(store, material, topology, kind, target_E_mpa):
    """Relative density that gives target_E_mpa, plus warnings and the fit used.

    Returns (density or None, fit or None, list of warning strings).
    """
    mat = store.get("materials", {}).get(material)
    if not mat:
        return None, None, [f"No fitted data for {material}: run run_fea.py and fit_properties.py"]
    fit = fit_for(store, material, topology, kind)
    if not fit:
        have = ", ".join(k.replace("|", " ") for k in mat.get("fits", {})) or "none"
        return None, None, [f"No fit for {topology} {kind} in {material} (fitted: {have})"]
    E_s = float(mat["E_MPa"])
    density = tc.density_for_stiffness(target_E_mpa, E_s, fit["C"], fit["n"])
    warnings = []
    lo, hi = fit["density_min"], fit["density_max"]
    E_lo = fit["C"] * E_s * lo ** fit["n"]
    E_hi = fit["C"] * E_s * hi ** fit["n"]
    if density < lo or density > hi:
        warnings.append(f"Outside tested range: this fit covers {E_lo:.0f}-{E_hi:.0f} MPa "
                        f"(density {lo:.2f}-{hi:.2f}); the result is an extrapolation")
    if not 0.0 < density < 1.0:
        return None, fit, [f"{target_E_mpa:.0f} MPa is not reachable with {topology} {kind} "
                           f"in {material}"] + warnings
    return density, fit, warnings
