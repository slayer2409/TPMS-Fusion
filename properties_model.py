"""Phase 2, step 5: turn a target stiffness into a relative density (no Fusion imports).

Reads properties.json written by fit_properties.py:
    {"materials": {"PLA": {"E_MPa": 3000, ..., "fits": {"Gyroid|sheet": {"C":.., "n":.., ...}}}}}

The fits give E*/Es, which is the same for every isotropic material to within about 1.6%
(checked by FEA for Poisson's ratio 0.30-0.40). So a fit made with one material is reused
for any other: only that material's Young's modulus Es changes the answer in MPa.
"""
import json
import os

import tpms_core as tc

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "properties.json")
MATERIALS_PATH = os.path.join(HERE, "materials.json")

# Fusion reports each material property with a units name (e.g. Young's modulus in
# "Kilopascal" for the built-in library). Conversion factors to MPa and g/cm^3:
PRESSURE_TO_MPA = {
    "Pascal": 1e-6, "Kilopascal": 1e-3, "Megapascal": 1.0, "Gigapascal": 1e3,
    "NewtonPerSquareMeter": 1e-6, "NewtonPerSquareMillimeter": 1.0,
    "PoundForcePerSquareInch": 6.894757e-3, "KilopoundForcePerSquareInch": 6.894757,
}
DENSITY_TO_G_CM3 = {
    "KilogramPerCubicMeter": 1e-3, "GramPerCubicCentimeter": 1.0,
    "KilogramPerCubicCentimeter": 1e3, "PoundMassPerCubicInch": 27.679905,
    "PoundMassPerCubicFoot": 0.016018463,
}


class UnknownUnits(ValueError):
    pass


def to_mpa(value, units):
    if units not in PRESSURE_TO_MPA:
        raise UnknownUnits(f"Young's modulus is in '{units}', which the add-in does not know yet")
    return float(value) * PRESSURE_TO_MPA[units]


def to_g_cm3(value, units):
    if units not in DENSITY_TO_G_CM3:
        raise UnknownUnits(f"Density is in '{units}', which the add-in does not know yet")
    return float(value) * DENSITY_TO_G_CM3[units]


def format_modulus(E_mpa):
    return f"{E_mpa / 1000:.3g} GPa" if E_mpa >= 1000 else f"{E_mpa:.3g} MPa"


BUILT_IN_PATH = os.path.join(HERE, "default_properties.json")


def load(path=None):
    """The properties store.

    With no path: your own properties.json (if you ran fit_properties.py) plus the built-in
    calibration shipped with the add-in, yours first. With a path: just that file.
    """
    if path is not None:
        if not os.path.exists(path):
            return {"materials": {}}
        with open(path) as fh:
            return json.load(fh)
    store = load(DEFAULT_PATH)
    if os.path.exists(BUILT_IN_PATH):
        with open(BUILT_IN_PATH) as fh:
            for name, material in json.load(fh).get("materials", {}).items():
                store.setdefault("materials", {}).setdefault(name, material)
    return store


def load_materials(path=MATERIALS_PATH):
    """Your own materials (e.g. measured printed-PLA values), without the _note entry."""
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith("_")}


def materials_with_fits(store):
    return [name for name, m in store.get("materials", {}).items() if m.get("fits")]


def fit_for(store, material, topology, kind):
    """The fitted C, n entry for this material/topology/kind, or None."""
    return store.get("materials", {}).get(material, {}).get("fits", {}).get(f"{topology}|{kind}")


def reference_fit(store, topology, kind, prefer=None):
    """A fit for this topology/kind from any material (prefer the named one). (fit, source)."""
    names = materials_with_fits(store)
    if prefer in names:
        names.remove(prefer)
        names.insert(0, prefer)
    for name in names:
        fit = fit_for(store, name, topology, kind)
        if fit:
            return fit, name
    return None, None


def density_for_target_es(store, topology, kind, target_E_mpa, E_s_mpa, prefer=None):
    """Relative density giving target_E_mpa in a material of modulus E_s_mpa.

    Returns (density or None, fit or None, source material of the fit, warnings).
    """
    fit, source = reference_fit(store, topology, kind, prefer)
    if not fit:
        have = sorted({k.replace("|", " ") for m in store.get("materials", {}).values()
                       for k in m.get("fits", {})}) or ["none"]
        return None, None, None, [f"No fit for {topology} {kind} yet (fitted: {', '.join(have)}). "
                                  "Add it with make_samples.py, run_fea.py and fit_properties.py"]
    density = tc.density_for_stiffness(target_E_mpa, E_s_mpa, fit["C"], fit["n"])
    lo, hi = fit["density_min"], fit["density_max"]
    E_lo = fit["C"] * E_s_mpa * lo ** fit["n"]
    E_hi = fit["C"] * E_s_mpa * hi ** fit["n"]
    warnings = []
    if density < lo or density > hi:
        warnings.append(f"Outside tested range: for this material the fit covers "
                        f"{E_lo:.0f}-{E_hi:.0f} MPa (density {lo:.2f}-{hi:.2f}); "
                        "the result is an extrapolation")
    ratio = fit.get("diag_over_axis")
    if ratio and ratio < 0.75:
        warnings.append(f"Direction matters: {topology} {kind} is {1 / ratio:.1f}x SOFTER when "
                        "loaded diagonally to the cell axes. E* holds only along X, Y or Z, so "
                        "line the main load up with one of them")
    elif ratio and ratio > 1.33:
        warnings.append(f"Direction matters: {topology} {kind} is {ratio:.1f}x stiffer when "
                        "loaded diagonally to the cell axes. E* is the along-X/Y/Z value, so "
                        "loads at an angle will be stiffer than asked")
    if not 0.0 < density < 1.0:
        return None, fit, source, [f"{target_E_mpa:.0f} MPa is not reachable with {topology} "
                                   f"{kind} in a material of {format_modulus(E_s_mpa)}"] + warnings
    return density, fit, source, warnings


def density_for_target(store, material, topology, kind, target_E_mpa):
    """Same, for a material stored in properties.json. Returns (density, fit, warnings)."""
    mat = store.get("materials", {}).get(material)
    if not mat:
        return None, None, [f"No fitted data for {material}: run run_fea.py and fit_properties.py"]
    density, fit, _, warnings = density_for_target_es(
        store, topology, kind, target_E_mpa, float(mat["E_MPa"]), prefer=material)
    return density, fit, warnings


def cubic_stiffness(fit, density, E_s_mpa):
    """Full 6x6 stiffness (MPa, Voigt) of the homogenised lattice at a relative density.

    Rebuilt from three power laws: E along the cell axes, shear G, and E along the
    diagonal [111]. Needs a fit made by fit_properties.py with FEA results (G, E_diag).
    """
    import numpy as np

    def law(f):
        return f["C"] * density ** f["n"] * E_s_mpa
    if "G" not in fit or "E_diag" not in fit:
        raise ValueError("this fit has no shear/diagonal data: rerun run_fea.py and fit_properties.py")
    E100, G, E111 = law(fit), law(fit["G"]), law(fit["E_diag"])
    s11, s44 = 1.0 / E100, 1.0 / G
    # 1/E111 = s11 - (2/3)(s11 - s12 - s44/2)  ->  solve for s12
    s12 = s11 - s44 / 2.0 - 1.5 * (s11 - 1.0 / E111)
    S = np.zeros((6, 6))
    S[:3, :3] = s12
    S[np.arange(3), np.arange(3)] = s11
    S[np.arange(3, 6), np.arange(3, 6)] = s44
    C = np.linalg.inv(S)
    if np.linalg.eigvalsh(C).min() <= 0:
        raise ValueError(f"the fitted stiffness is not physically possible at density "
                         f"{density:.3f}; refit, or stay inside the tested density range")
    return C
