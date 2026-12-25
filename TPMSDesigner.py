"""TPMS Designer: Fusion add-in.

Adds a "TPMS Lattice" button to Solid > Create. The user picks a body, a topology,
sheet or network, a cell size and a TARGET RELATIVE DENSITY; the add-in solves for
the level-set threshold, builds the lattice clipped to the body, and imports it as
a mesh body. All maths lives in tpms_core.py (no Fusion imports, testable on its own).
"""
import os
import sys
import tempfile
import threading
import time
import traceback

import adsk.core
import adsk.fusion

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.modules.pop("lib_installer", None)
import lib_installer                                   # noqa: E402  (standard library only)

_LEGACY_LIB = os.path.join(_HERE, "lib")               # libraries installed by hand (setup_mac.sh)
_OWN_MODULES = ("tpms_core", "properties_model", "stl_writer", "fea_homogenize", "modal",
                "frequency_design")
_LIBRARIES = ("numpy", "scipy", "skimage", "lazy_loader", "pyamg")
_IMPORT_ERROR = None
np = tc = pm = fd = write_binary_stl = None


def _library_path():
    """The add-in's own library folder for THIS Python, else the hand-installed one."""
    return lib_installer.lib_dir(_HERE) if lib_installer.is_installed(_HERE) else _LEGACY_LIB


def _load_modules():
    """Import the maths libraries and the add-in's modules; record why if that fails."""
    global np, tc, pm, fd, write_binary_stl, _IMPORT_ERROR
    for path in (lib_installer.lib_dir(_HERE), _LEGACY_LIB):
        while path in sys.path:
            sys.path.remove(path)
    sys.path.insert(0, _library_path())
    # Fusion keeps modules in memory between add-in restarts; forget ours so updates load.
    for name in _OWN_MODULES:
        sys.modules.pop(name, None)
    try:
        import importlib.util
        import numpy
        for library in _LIBRARIES[1:]:
            if importlib.util.find_spec(library) is None:
                raise ImportError(f"{library} is not installed")
        import tpms_core
        import properties_model
        import frequency_design
        from stl_writer import write_binary_stl as writer
        np, tc, pm, fd, write_binary_stl = numpy, tpms_core, properties_model, frequency_design, writer
        _IMPORT_ERROR = None
    except Exception:
        _IMPORT_ERROR = traceback.format_exc()
        for name in list(sys.modules):                 # drop half-loaded libraries before a retry
            if name.split(".")[0] in _LIBRARIES + _OWN_MODULES:
                sys.modules.pop(name, None)


_load_modules()


def _diagnosis():
    import platform
    return (f"Fusion's Python: {sys.version_info.major}.{sys.version_info.minor} on "
            f"{platform.system()} {platform.machine()}\n"
            f"Library folder: {_library_path()}\n"
            f"Installed for this Python: {'yes' if lib_installer.is_installed(_HERE) else 'no'}")


def _offer_setup():
    """First run (or Fusion changed its Python): download the libraries. True when ready."""
    first = not os.path.isdir(_LEGACY_LIB) or not os.listdir(_LEGACY_LIB)
    reason = ("This is the first run on this computer." if first else
              "Fusion now uses a different Python version than the installed libraries.")
    answer = _ui.messageBox(
        f"TPMS Designer needs its maths libraries (NumPy, SciPy, scikit-image, pyamg).\n\n"
        f"{reason}\n\nDownload them now? About 65 MB from pypi.org, the official Python "
        "package index, saved inside the add-in's own folder. It takes a minute or two and "
        "is only needed once.",
        "TPMS Designer: one-time setup",
        adsk.core.MessageBoxButtonTypes.YesNoButtonType,
        adsk.core.MessageBoxIconTypes.QuestionIconType)
    if answer != adsk.core.DialogResults.DialogYes:
        return False
    dialog = _ui.createProgressDialog()
    dialog.isCancelButtonShown = False
    dialog.show("TPMS Designer setup", "Starting...", 0, 10, 0)

    def progress(step, total, text):
        dialog.maximumValue = total
        dialog.progressValue = step
        dialog.message = text
        adsk.doEvents()
    try:
        lib_installer.install(_HERE, progress)
    except Exception as exc:
        dialog.hide()
        _ui.messageBox(f"The download did not finish:\n\n{exc}\n\nCheck the internet connection "
                       "(a company firewall may block pypi.org), then switch the add-in off and "
                       "on to try again.", "TPMS Designer setup")
        return False
    dialog.hide()
    _load_modules()
    if _IMPORT_ERROR is None:
        _ui.messageBox("Setup finished. Find TPMS Lattice under Solid > Create.",
                       "TPMS Designer")
        return True
    report = f"{_diagnosis()}\n\n{_IMPORT_ERROR}"         # downloaded, but still not loading
    try:
        with open(os.path.join(_HERE, "tpms_error.log"), "w") as fh:
            fh.write(report)
    except OSError:
        pass
    _ui.messageBox("The libraries were downloaded but did not load.\n\n"
                   f"{report}\n\nThis report is also saved as tpms_error.log in the add-in folder.",
                   "TPMS Designer setup")
    return False


CMD_ID = "tpmsDesignerLattice"
PANEL_ID = "SolidCreatePanel"
CM = 10.0                                              # Fusion API length unit is cm

_app = None
_ui = None
_handlers = []                                         # keep handlers alive
_store = {"materials": {}}                             # fitted properties, reloaded per dialog
_materials = {}                                        # your own materials.json entries
SET_DENSITY = "Relative density"
SET_STIFFNESS = "Stiffness E* (MPa)"
SET_FREQUENCY = "Natural frequency (Hz)"
SET_LOAD = "Load case (max deflection)"
OUT_FUSION = "Mesh body in Fusion"
OUT_STL = "STL file (best for heavy lattices)"
LABELS = {   # input id: (short label that fits the dialog, tooltip with the full meaning)
    "body": ("Body", "The solid body to fill with lattice"),
    "topology": ("Lattice", "Lattice shape (topology)"),
    "equation": ("f(x,y,z)", "Your own surface equation in x, y, z"),
    "kind": ("Type", "Sheet: thin walls. Network: solid struts"),
    "cell": ("Cell", "Cell size: the length of one repeating unit of the lattice"),
    "setby": ("Set by", "What you specify; the add-in works out the rest"),
    "density": ("Density", "Target relative density: lattice volume / solid volume"),
    "material": ("Material", "From the body's Fusion physical material, or your materials.json"),
    "target_E": ("E* MPa", "Target stiffness of the lattice (Young's modulus along X, Y, Z) in MPa"),
    "clamp": ("Fixed", "Faces that are held fixed: flat faces, bolt holes, any shape. None = free part"),
    "load": ("Loaded", "Faces the force acts on (any shape)"),
    "force": ("Force N", "Total force in newtons, shared between the loaded faces"),
    "direction": ("Along", "Direction the force pushes in"),
    "maxdefl": ("Limit", "Largest deflection allowed anywhere on the part"),
    "target_f": ("Freq Hz", "Target first natural frequency in Hz"),
    "minskin": ("Min skin", "Thinnest solid skin your printer can make"),
    "skin": ("Skin", "Solid outer skin thickness (0 = none)"),
    "autores": ("Auto mesh", "Choose the mesh resolution from the wall thickness"),
    "res": ("Voxels", "Mesh resolution: voxels per cell"),
    "minwall": ("Min wall", "Thinnest lattice wall your printer can make"),
    "output": ("Output", "Where the lattice goes: a mesh body in Fusion, or straight to an STL "
                         "file (much faster for lattices with millions of triangles)"),
    "info": ("Result", "What will be built, with warnings"),
}


def _label(input_id):
    """Short dialog label. Fusion fixes an input's name when it is created, so it is set there."""
    return LABELS[input_id][0]
DIRECTIONS = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
              "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
FROM_BODY = "From selected body (Fusion material)"
_freq = {"key": None, "density": None, "note": "", "warnings": [],   # last frequency result
         "skin_mm": 0.0, "skin_near": None}
_part_cache = {"key": None, "part": None}              # voxel model of the body, reused


def _fail(where):
    if _ui:
        _ui.messageBox(f"TPMS Designer failed in {where}:\n\n{traceback.format_exc()}")


# ---------------------------------------------------------------------------
# Reading the dialog
# ---------------------------------------------------------------------------
class InputProblem(ValueError):
    """A settings problem to show the user plainly (not a bug)."""


def _read_inputs(inputs):
    topo = inputs.itemById("topology").selectedItem.name
    surface = tc.get_surface(inputs.itemById("equation").value) if topo == "Custom" \
        else tc.SURFACES[topo]
    kind = inputs.itemById("kind").selectedItem.name.split()[0].lower()   # sheet/network
    p = {
        "surface": surface, "topology": topo, "kind": kind,
        "cell_mm": inputs.itemById("cell").value * CM,
        "density": inputs.itemById("density").value,
        "res": inputs.itemById("res").value,
        "min_wall": inputs.itemById("minwall").value * CM,
        "target_note": "", "warnings": [],
        "skin_mm": inputs.itemById("skin").value * CM, "skin_near": None,
    }
    setby = inputs.itemById("setby").selectedItem.name
    if setby == SET_STIFFNESS:
        target = inputs.itemById("target_E").value
        label, E_s, _, _, warnings = _chosen_material(inputs)
        if not pm.materials_with_fits(_store):
            raise InputProblem("No fits yet: run run_fea.py and fit_properties.py, "
                               "then reopen this dialog")
        density, fit, source, fit_warnings = pm.density_for_target_es(
            _store, topo, kind, target, E_s, prefer=label)
        if density is None:
            raise InputProblem(fit_warnings[0])
        p.update(density=density, warnings=warnings + fit_warnings,
                 target_note=(f"{label}: Es = {pm.format_modulus(E_s)}<br>"
                              f"E* {target:.0f} MPa → density {density:.3f} "
                              f"(fit C = {fit['C']:.3f}, n = {fit['n']:.2f}, from {source} FEA)"))
    elif setby in (SET_FREQUENCY, SET_LOAD):
        if _freq["key"] is None or _freq["key"] != _frequency_key(inputs):
            raise InputProblem(
                "Click 'Design for this load' to find the lightest design" if setby == SET_LOAD else
                "Click 'Tune this lattice' to tune the chosen lattice to this frequency, or "
                "'Compare all lattices' to rank them")
        p.update(density=_freq["density"], target_note=_freq["note"],
                 warnings=list(_freq["warnings"]), skin_mm=_freq["skin_mm"],
                 skin_near=_freq["skin_near"])
    error, warning = tc.connectivity_check(topo, kind, p["density"])
    if error:
        raise InputProblem(error)
    if warning:
        p["warnings"].append(warning)
    if inputs.itemById("autores").value:               # mesh fine enough for these walls
        needed = tc.resolution_for(surface, kind, p["density"], p["cell_mm"])
        p["res"] = needed
        sel = inputs.itemById("body")
        if sel.selectionCount:
            bmin, bmax = _bbox_mm(adsk.fusion.BRepBody.cast(sel.selection(0).entity))
            most = tc.max_voxels_per_cell(bmin, bmax, p["cell_mm"])
            if most and needed > most:
                p["res"] = most
                p["mesh_capped"] = True
                clean = 1.5 * p["cell_mm"] / most
                p["warnings"].append(
                    f"This part is too large to mesh such thin walls fully (needs {needed} voxels "
                    f"per cell, the limit here is {most}), so thin walls may show holes. Walls of "
                    f"{clean:.2f} mm or more mesh cleanly: raise Min wall to {clean:.1f} mm and design "
                    f"again, or raise the density")
    return p


def _selected_body(inputs):
    sel = inputs.itemById("body")
    if not sel.selectionCount:
        raise InputProblem("Select a body first")
    return adsk.fusion.BRepBody.cast(sel.selection(0).entity)


def _chosen_material(inputs):
    """(name, E MPa, Poisson's ratio, density g/cm^3, warnings) for the Material choice."""
    choice = inputs.itemById("material").selectedItem.name
    if choice == FROM_BODY:
        return _body_material(_selected_body(inputs))
    m = _materials[choice]
    return choice, float(m["E_MPa"]), float(m.get("poisson", 0.35)), float(m["density_g_cm3"]), []


def _body_material(body):
    """(name, E MPa, Poisson's ratio, density g/cm^3, warnings) from the body's Fusion material."""
    mat = body.material
    props = mat.materialProperties

    def prop(prop_id, name):
        return props.itemById(prop_id) or props.itemByName(name)

    young = prop("structural_Young_modulus", "Young's Modulus")
    if young is None:
        raise InputProblem(f"'{mat.name}' has no Young's modulus. Pick another material, "
                           "or choose one of yours in the Material list")
    try:
        E_s = pm.to_mpa(young.value, young.units)
    except pm.UnknownUnits as exc:
        raise InputProblem(f"{exc}. Choose one of your own materials instead")
    warnings = []
    xyz = [prop(f"structural_Young_modulus_{a}", f"Young's Modulus {a}") for a in "XYZ"]
    values = [pm.to_mpa(q.value, q.units) for q in xyz if q is not None]
    if len(values) == 3 and max(values) > 1.01 * min(values):
        warnings.append(f"'{mat.name}' is anisotropic (E from {pm.format_modulus(min(values))} "
                        f"to {pm.format_modulus(max(values))}); using its main value")
    nu_prop = prop("structural_Poisson_ratio", "Poisson's Ratio")
    nu = float(nu_prop.value) if nu_prop is not None else 0.35
    rho_prop = prop("structural_Density", "Density")
    try:
        rho = pm.to_g_cm3(rho_prop.value, rho_prop.units) if rho_prop is not None else None
    except pm.UnknownUnits as exc:
        raise InputProblem(f"{exc}. Choose one of your own materials instead")
    if rho is None:
        raise InputProblem(f"'{mat.name}' has no density. Pick another material")
    return mat.name, E_s, nu, rho, warnings


def _face_region(face):
    """A clamped or loaded face for the solvers. Any face works (flat at any angle, a bolt
    hole, a curved surface): it is passed as its triangles. If Fusion cannot give the
    face's triangles, a flat face parallel to X, Y or Z is still accepted."""
    try:
        calc = face.meshManager.createMeshCalculator()
        calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh)
        mesh = calc.calculate()
        points = np.array(mesh.nodeCoordinatesAsDouble, dtype=float).reshape(-1, 3) * CM
        index = np.array(mesh.nodeIndices, dtype=int).reshape(-1, 3)
        if len(index):
            return {"tris": points[index]}
    except Exception:
        pass
    plane = face.geometry
    if plane.surfaceType != adsk.core.SurfaceTypes.PlaneSurfaceType:
        raise InputProblem("This face could not be read: pick a flat face")
    n = [plane.normal.x, plane.normal.y, plane.normal.z]
    axis = int(np.argmax(np.abs(n)))
    if abs(n[axis]) < 0.999:
        raise InputProblem("This face could not be read: pick a face parallel to X, Y or Z")
    origin = [plane.origin.x, plane.origin.y, plane.origin.z]
    box = face.boundingBox
    lo = [box.minPoint.x * CM, box.minPoint.y * CM, box.minPoint.z * CM]
    hi = [box.maxPoint.x * CM, box.maxPoint.y * CM, box.maxPoint.z * CM]
    others = [a for a in range(3) if a != axis]
    return (axis, origin[axis] * CM, (lo[others[0]], hi[others[0]]), (lo[others[1]], hi[others[1]]))


def _clamp_regions(inputs, input_id="clamp"):
    """Selected faces as solver regions, plus a token to notice when the selection changes."""
    sel = inputs.itemById(input_id)
    regions, tokens = [], []
    for i in range(sel.selectionCount):
        face = adsk.fusion.BRepFace.cast(sel.selection(i).entity)
        regions.append(_face_region(face))
        tokens.append(face.tempId)
    return regions, tuple(sorted(tokens))


def _loads(inputs):
    """Load regions with their force vectors, and a token for change detection."""
    if inputs.itemById("setby").selectedItem.name != SET_LOAD:
        return [], ()
    regions, faces = _clamp_regions(inputs, "load")
    if not regions:
        raise InputProblem("Pick the face(s) the force acts on")
    force = inputs.itemById("force").value
    if force <= 0:
        raise InputProblem("Force must be above 0")
    name = inputs.itemById("direction").selectedItem.name
    vector = tuple(force * c / len(regions) for c in DIRECTIONS[name])     # shared between faces
    loads = [dict(r, force=vector) if isinstance(r, dict) else r + (vector,) for r in regions]
    return loads, (faces, round(force, 6), name)


def _frequency_key(inputs):
    """Everything a design result depends on, to know when it is out of date."""
    try:
        body = _selected_body(inputs)
        _, faces = _clamp_regions(inputs)
        _, load_token = _loads(inputs)
    except InputProblem:
        return None
    mode = inputs.itemById("setby").selectedItem.name
    goal = inputs.itemById("maxdefl").value if mode == SET_LOAD else inputs.itemById("target_f").value
    return (body.entityToken, faces, load_token, mode, round(inputs.itemById("minskin").value, 5),
            round(inputs.itemById("minwall").value, 5), round(inputs.itemById("cell").value, 5),
            inputs.itemById("material").selectedItem.name,
            inputs.itemById("topology").selectedItem.name,
            inputs.itemById("kind").selectedItem.name, round(goal, 6))


def _part_model(inputs):
    """The body's voxel model with material, clamps and loads (built once, then reused)."""
    body = _selected_body(inputs)
    regions, faces = _clamp_regions(inputs)
    loads, load_token = _loads(inputs)
    name, E_s, nu, rho, warnings = _chosen_material(inputs)
    key = (body.entityToken, faces, load_token, name)
    if _part_cache["key"] != key:
        try:
            part = fd.Part(_body_triangles_mm(body), E_s, nu, rho, clamp_regions=regions,
                           voxels_across=8, loads=loads)
        except ValueError as exc:
            raise InputProblem(str(exc))
        _part_cache.update(key=key, part=part)
    return _part_cache["part"], name, warnings


def _fit_with_shear(topo, kind):
    fit, source = pm.reference_fit(_store, topo, kind)
    if not fit:
        raise InputProblem(f"No fit for {topo} {kind}: run make_samples.py, run_fea.py and "
                           "fit_properties.py")
    if "G" not in fit or "E_diag" not in fit:
        raise InputProblem("This fit has no shear data: rerun run_fea.py and fit_properties.py")
    return fit


def _cells_note(inputs, part):
    """Warn about too few cells; say what allowance was made for cells cut at the surface."""
    across = part.thinnest_mm() / (inputs.itemById("cell").value * CM)
    notes = []
    if across < 3.5:
        notes.append(f"Only {across:.1f} cells across the thinnest side: predictions are unreliable "
                     "below about 4. Use smaller cells")
    if part.surface_k < 0.995:
        notes.append(f"Includes an allowance for cells cut at the surface ({across:.1f} cells across): "
                     f"unskinned lattice counted at {part.surface_k * 100:.0f}% stiffness")
    return notes


def _set_lattice(inputs, part, topo, kind):
    part.set_lattice(topo, kind, inputs.itemById("cell").value * CM)


def _calculate_frequency(inputs):
    """Density of the chosen lattice for the target frequency; result kept in _freq."""
    topo = inputs.itemById("topology").selectedItem.name
    kind = inputs.itemById("kind").selectedItem.name.split()[0].lower()
    target = inputs.itemById("target_f").value
    if topo == "Custom":
        raise InputProblem("Frequency targeting needs a fitted topology, not a custom equation")
    fit = _fit_with_shear(topo, kind)
    _ui.progressBar.showBusy("Calculating natural frequencies...")
    try:
        part, name, warnings = _part_model(inputs)
        _set_lattice(inputs, part, topo, kind)
        f_solid = part.frequency()
        density, samples = fd.density_for_frequency(part, fit, target)
    finally:
        _ui.progressBar.hide()
    f_range = (min(s[1] for s in samples), max(s[1] for s in samples))
    held = "free" if not part.clamps else f"{len(part.clamps)} clamped face(s)"
    head = (f"{name}, {held}: solid part f1 = {f_solid:.0f} Hz, mass {part.mass_g:.0f} g<br>"
            f"{topo} {kind} reaches {f_range[0]:.0f}-{f_range[1]:.0f} Hz")
    if density is None:
        _freq.update(key=None)
        raise InputProblem(head.replace("<br>", ". ") + f", not {target:.0f} Hz. Try 'Compare all "
                           "lattices', or a different target")
    _freq.update(key=_frequency_key(inputs), density=density, warnings=warnings + _cells_note(inputs, part),
                 skin_mm=0.0, skin_near=None,
                 note=head + f"<br>Target {target:.0f} Hz → density {density:.3f}, "
                             f"mass {density * part.mass_g:.0f} g ({density * 100:.0f}% of solid)")


def _compare_lattices(inputs):
    """Rank every fitted lattice for the target; select the lightest and keep its result."""
    target = inputs.itemById("target_f").value
    _ui.progressBar.showBusy("Comparing all lattices...")
    try:
        part, name, warnings = _part_model(inputs)
        hits, ranges = fd.compare_all(part, _store, target,
                                      cell_size_mm=inputs.itemById("cell").value * CM)
    finally:
        _ui.progressBar.hide()
    if not hits:
        lo = min(r[0] for r in ranges.values())
        hi = max(r[1] for r in ranges.values())
        raise InputProblem(f"No lattice reaches {target:.0f} Hz in this part (reachable: "
                           f"{lo:.0f}-{hi:.0f} Hz without a skin)")
    best_key, best_density = hits[0]
    topo, kind = best_key.split("|")
    _set_lattice(inputs, part, topo, kind)
    _select(inputs.itemById("topology"), topo)
    _select(inputs.itemById("kind"), "Sheet (thin walls)" if kind == "sheet" else "Network (solid)")
    ranking = "<br>".join(f"{i}. {k.replace('|', ' ')}: density {d:.3f}, {d * part.mass_g:.0f} g"
                          for i, (k, d) in enumerate(hits[:5], 1))
    _freq.update(key=_frequency_key(inputs), density=best_density, warnings=warnings + _cells_note(inputs, part),
                 skin_mm=0.0, skin_near=None,
                 note=(f"Lightest lattices for {target:.0f} Hz (solid part {part.mass_g:.0f} g):<br>"
                       f"{ranking}<br>Selected: {topo} {kind}"))


def _tune_lattice(inputs):
    """Tune THIS lattice (density + solid skin) to the target frequency, at the lowest mass."""
    topo = inputs.itemById("topology").selectedItem.name
    kind = inputs.itemById("kind").selectedItem.name.split()[0].lower()
    target = inputs.itemById("target_f").value
    min_skin = inputs.itemById("minskin").value * CM
    if topo == "Custom":
        raise InputProblem("Frequency targeting needs a fitted topology, not a custom equation")
    if min_skin <= 0:
        raise InputProblem("Min skin must be above 0")
    fit = _fit_with_shear(topo, kind)
    d_print = _printable_density(inputs, topo, kind, fit)
    _ui.progressBar.showBusy(f"Tuning {topo} {kind} to {target:.0f} Hz...")
    try:
        part, name, warnings = _part_model(inputs)
        _set_lattice(inputs, part, topo, kind)
        f_solid = part.frequency()
        result = fd.tune(part, fit, target, min_skin_mm=min_skin, density_min=d_print)
    finally:
        _ui.progressBar.hide()
    if d_print:
        warnings = warnings + [f"Density kept at {d_print:.2f} or more so walls are at least the "
                               "printer's minimum; larger cells would allow lighter designs"]
    held = "free" if not part.clamps else f"{len(part.clamps)} clamped face(s)"
    head = f"{name}, {held}: solid part f1 = {f_solid:.0f} Hz, mass {part.mass_g:.0f} g"
    best = result["best"]
    if best is None:
        _freq.update(key=None)
        lo, hi = result["reach"]
        gap = (" A free part cannot use a partial skin, so some targets between 'no skin' and "
               "'thinnest skin' have no exact design." if not part.clamps and lo < target < hi else "")
        raise InputProblem(f"{head}. {topo} {kind} cannot be tuned to {target:.0f} Hz in this part "
                           f"(reachable: {lo:.0f}-{hi:.0f} Hz).{gap}")
    if best["skin_mm"] <= 0:
        skin_text = "no skin needed"
    elif best["extent_mm"] is None:
        skin_text = f"skin {best['skin_mm']:.2f} mm over the whole part"
    else:
        skin_text = (f"skin {best['skin_mm']:.2f} mm reaching {best['extent_mm']:.1f} mm from the "
                     "clamped face(s)")
    _freq.update(key=_frequency_key(inputs), density=best["density"],
                 skin_mm=best["skin_mm"],
                 skin_near=part.skin_near(best["extent_mm"]) if best["skin_mm"] > 0 else None,
                 warnings=warnings + _cells_note(inputs, part),
                 note=(f"{head}<br>Tuned {topo} {kind} to {best['f']:.0f} Hz: density "
                       f"{best['density']:.3f}, {skin_text}<br>Mass {best['mass'] * part.mass_g:.0f} g "
                       f"({best['mass'] * 100:.0f}% of solid)"))


def _printable_density(inputs, topo, kind, fit):
    """Lowest density whose sheet walls reach the printer's minimum wall (None if no limit)."""
    if kind != "sheet":
        return None
    surface, cell = tc.SURFACES[topo], inputs.itemById("cell").value * CM
    min_wall = inputs.itemById("minwall").value * CM

    def wall(d):
        return tc.wall_thickness_mm(surface, tc.solve_threshold(surface, kind, d, n=48), cell, n=48)
    lo, hi = fit["density_min"], fit["density_max"]
    if wall(lo) >= min_wall:
        return None
    if wall(hi) < min_wall:
        raise InputProblem(f"With {cell:g} mm cells, {topo} sheet walls stay thinner than the printer's "
                           f"minimum wall ({min_wall:g} mm) at every tested density. Use larger cells")
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if wall(mid) < min_wall else (lo, mid)
    return hi


def _design_for_load(inputs):
    """Lightest density + skin of THIS lattice that keeps deflection within the limit."""
    topo = inputs.itemById("topology").selectedItem.name
    kind = inputs.itemById("kind").selectedItem.name.split()[0].lower()
    limit = inputs.itemById("maxdefl").value * CM
    min_skin = inputs.itemById("minskin").value * CM
    if topo == "Custom":
        raise InputProblem("Load-case design needs a fitted topology, not a custom equation")
    if limit <= 0 or min_skin <= 0:
        raise InputProblem("Limit and Min skin must be above 0")
    if not inputs.itemById("clamp").selectionCount:
        raise InputProblem("Pick the face(s) that are held fixed")
    fit = _fit_with_shear(topo, kind)
    d_print = _printable_density(inputs, topo, kind, fit)
    _ui.progressBar.showBusy(f"Designing {topo} {kind} for this load...")
    try:
        part, name, warnings = _part_model(inputs)
        _set_lattice(inputs, part, topo, kind)
        try:
            solid_mm, _ = part.deflection()
            result = fd.tune_deflection(part, fit, limit, min_skin_mm=min_skin, density_min=d_print)
        except ValueError as exc:
            raise InputProblem(str(exc))
    finally:
        _ui.progressBar.hide()
    force = inputs.itemById("force").value
    head = (f"{name}: {force:g} N in {inputs.itemById('direction').selectedItem.name}. "
            f"Solid part deflects {solid_mm:.3g} mm, mass {part.mass_g:.0f} g")
    if solid_mm > limit:
        _freq.update(key=None)
        raise InputProblem(f"{head}. Even the solid part exceeds {limit:g} mm: the part itself "
                           "needs to be stiffer (thicker, or a stiffer material)")
    best = result["best"]
    if best is None:
        _freq.update(key=None)
        raise InputProblem(f"{head}. {topo} {kind} cannot keep deflection within {limit:g} mm here "
                           f"(best it reaches: {result['reach'][0]:.3g} mm). Try another topology")
    if best["skin_mm"] <= 0:
        skin_text = "no skin needed"
    elif best["extent_mm"] is None:
        skin_text = f"skin {best['skin_mm']:.2f} mm over the whole part"
    else:
        skin_text = (f"skin {best['skin_mm']:.2f} mm reaching {best['extent_mm']:.1f} mm from the "
                     "clamped face(s)")
    if d_print:
        warnings = warnings + [f"Density kept at {d_print:.2f} or more so walls are at least the "
                               "printer's minimum; larger cells would allow lighter designs"]
    warnings = warnings + ["Stiffness only: this does not check that the part is strong enough "
                           "not to break under the load"]
    _freq.update(key=_frequency_key(inputs), density=best["density"], skin_mm=best["skin_mm"],
                 skin_near=part.skin_near(best["extent_mm"]) if best["skin_mm"] > 0 else None,
                 warnings=warnings + _cells_note(inputs, part),
                 note=(f"{head}<br>Lightest {topo} {kind} within {limit:g} mm: density "
                       f"{best['density']:.3f}, {skin_text}<br>Deflection {best['deflection_mm']:.3g} mm, "
                       f"mass {best['mass'] * part.mass_g:.0f} g ({best['mass'] * 100:.0f}% of solid, "
                       f"saves {(1 - best['mass']) * part.mass_g:.0f} g)"))


def _select(dropdown, name):
    for item in dropdown.listItems:
        item.isSelected = item.name == name


def _body_triangles_mm(body):
    calc = body.meshManager.createMeshCalculator()
    calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh)
    mesh = calc.calculate()
    pts = np.array(mesh.nodeCoordinatesAsDouble, dtype=float).reshape(-1, 3) * CM
    idx = np.array(mesh.nodeIndices, dtype=int).reshape(-1, 3)
    return pts[idx]


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------
class CommandCreatedHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            cmd = args.command
            inputs = cmd.commandInputs

            sel = inputs.addSelectionInput("body", _label("body"), "Select the solid body to fill")
            sel.addSelectionFilter("SolidBodies")
            sel.setSelectionLimits(1, 1)

            topo = inputs.addDropDownCommandInput(
                "topology", _label("topology"), adsk.core.DropDownStyles.TextListDropDownStyle)
            for i, name in enumerate(list(tc.SURFACES) + ["Custom"]):
                topo.listItems.add(name, i == 0)
            eq = inputs.addStringValueInput(
                "equation", _label("equation"), "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)")
            eq.isVisible = False

            kind = inputs.addDropDownCommandInput(
                "kind", _label("kind"), adsk.core.DropDownStyles.TextListDropDownStyle)
            kind.listItems.add("Sheet (thin walls)", True)
            kind.listItems.add("Network (solid)", False)

            inputs.addValueInput("cell", _label("cell"), "mm", adsk.core.ValueInput.createByString("6 mm"))

            global _store, _materials
            _store = pm.load()                         # pick up new fits without restarting
            _materials = pm.load_materials()
            setby = inputs.addDropDownCommandInput(
                "setby", _label("setby"), adsk.core.DropDownStyles.TextListDropDownStyle)
            setby.listItems.add(SET_DENSITY, True)
            setby.listItems.add(SET_STIFFNESS, False)
            setby.listItems.add(SET_FREQUENCY, False)
            setby.listItems.add(SET_LOAD, False)
            inputs.addFloatSpinnerCommandInput("density", _label("density"), "", 0.05, 0.80, 0.01, 0.25)
            mat = inputs.addDropDownCommandInput(
                "material", _label("material"), adsk.core.DropDownStyles.TextListDropDownStyle)
            for i, name in enumerate([FROM_BODY] + list(_materials)):
                mat.listItems.add(name, i == 0)
            target = inputs.addFloatSpinnerCommandInput(
                "target_E", _label("target_E"), "", 1.0, 500000.0, 10.0, 300.0)
            clamp = inputs.addSelectionInput(
                "clamp", _label("clamp"), "Click here, then pick the faces held fixed: flat faces, "
                "bolt holes, any shape (none = free part)")
            clamp.addSelectionFilter("Faces")
            clamp.setSelectionLimits(0, 0)
            load = inputs.addSelectionInput(
                "load", _label("load"), "Click here, then pick the faces the force acts on (any shape)")
            load.addSelectionFilter("Faces")
            load.setSelectionLimits(0, 0)
            force = inputs.addFloatSpinnerCommandInput("force", _label("force"), "", 0.001, 1.0e7, 10.0, 50.0)
            direction = inputs.addDropDownCommandInput(
                "direction", _label("direction"), adsk.core.DropDownStyles.TextListDropDownStyle)
            for i, name in enumerate(DIRECTIONS):
                direction.listItems.add(name, name == "-Z")
            maxdefl = inputs.addValueInput("maxdefl", _label("maxdefl"), "mm",
                                           adsk.core.ValueInput.createByString("0.5 mm"))
            design = inputs.addBoolValueInput("design", "Design for this load", False, "", False)
            for item in (load, force, direction, maxdefl, design):
                item.isVisible = False
            target_f = inputs.addFloatSpinnerCommandInput(
                "target_f", _label("target_f"), "", 1.0, 1000000.0, 10.0, 450.0)
            minskin = inputs.addValueInput("minskin", _label("minskin"), "mm",
                                           adsk.core.ValueInput.createByString("0.8 mm"))
            tune = inputs.addBoolValueInput("tune", "Tune this lattice (density + skin)", False, "", False)
            calc = inputs.addBoolValueInput("calc", "Calculate density only", False, "", False)
            compare = inputs.addBoolValueInput("compare", "Compare all lattices", False, "", False)
            for item in (mat, target, clamp, target_f, minskin, tune, calc, compare):
                item.isVisible = False
            inputs.addValueInput("skin", _label("skin"), "mm",
                                 adsk.core.ValueInput.createByString("0 mm"))
            inputs.addBoolValueInput("autores", _label("autores"), True, "", True)
            manual_res = inputs.addIntegerSpinnerCommandInput("res", _label("res"), 8, 48, 2, 20)
            manual_res.isVisible = False
            inputs.addValueInput("minwall", _label("minwall"), "mm", adsk.core.ValueInput.createByString("0.4 mm"))
            output = inputs.addDropDownCommandInput(
                "output", _label("output"), adsk.core.DropDownStyles.TextListDropDownStyle)
            output.listItems.add(OUT_FUSION, True)
            output.listItems.add(OUT_STL, False)
            inputs.addTextBoxCommandInput("info", _label("info"), "", 6, True)
            for input_id, (_, tip) in LABELS.items():   # labels are fixed at creation; add tooltips
                item = inputs.itemById(input_id)
                try:
                    item.tooltip = tip
                except Exception:
                    pass
            try:
                cmd.setDialogInitialSize(460, 760)
                cmd.setDialogMinimumSize(380, 400)
            except Exception:
                pass

            for handler, event in ((ExecuteHandler(), cmd.execute),
                                   (InputChangedHandler(), cmd.inputChanged)):
                event.add(handler)
                _handlers.append(handler)
            _update_info(inputs)
        except Exception:
            _fail("dialog creation")


def _update_info(inputs):
    """Live estimate: threshold, wall thickness, and a warning if walls are too thin."""
    try:
        p = _read_inputs(inputs)
        t = tc.solve_threshold(p["surface"], p["kind"], p["density"], n=48)
        msg = (p["target_note"] + "<br>") if p["target_note"] else ""
        msg += "".join(f"<b>Warning: {w}</b><br>" for w in p["warnings"])
        msg += f"Threshold t = {t:.3f}"
        if p["kind"] == "sheet":
            wall = tc.wall_thickness_mm(p["surface"], t, p["cell_mm"], n=48)
            voxel = p["cell_mm"] / p["res"]
            msg += f"<br>Wall thickness ≈ {wall:.2f} mm (mesh: {p['res']} voxels per cell, {voxel:.2f} mm)"
            if wall < p["min_wall"]:
                msg += "<br><b>Warning: thinner than your printer's minimum wall</b>"
            if voxel > wall / 1.5 and not p.get("mesh_capped"):
                msg += "<br><b>Warning: voxels too coarse for these walls; expect holes. Raise Voxels per cell</b>"
        if p["skin_mm"] > 0:
            msg += f"<br>Solid skin {p['skin_mm']:.2f} mm" + (
                "" if p["skin_near"] is None else
                f" (within {p['skin_near'][1]:.0f} mm of the clamped faces)")
            if inputs.itemById("setby").selectedItem.name == SET_STIFFNESS:
                msg += "<br>Note: E* is for the lattice core; the skin adds stiffness on top"
        sel = inputs.itemById("body")
        if sel.selectionCount:
            bmin, bmax = _bbox_mm(adsk.fusion.BRepBody.cast(sel.selection(0).entity))
            _, counts = tc.grid_shape(bmin, bmax, p["cell_mm"], p["res"])
            n = int(np.prod(counts))
            msg += f"<br>Grid {counts[0]} x {counts[1]} x {counts[2]} = {n / 1e6:.1f} M points"
            tris = tc.estimate_triangles(bmin, bmax, p["cell_mm"], p["res"], p["kind"])
            msg += f"<br>Mesh ≈ {tris / 1e6:.1f} M triangles"
            if n > tc.MAX_VOXELS:
                fit = tc.max_voxels_per_cell(bmin, bmax, p["cell_mm"])
                msg += ("<br><b>Too large: set Voxels per cell to "
                        f"{fit} or less</b>" if fit else "<br><b>Too large: use a bigger cell size</b>")
            elif tris > 3e6:
                if inputs.itemById("output").selectedItem.name == OUT_STL:
                    msg += "<br>Heavy mesh, saved straight to an STL file"
                else:
                    msg += ("<br><b>Heavy mesh: Fusion will be slow to show it. Set Output to "
                            "STL file, or use a bigger cell size</b>")
        inputs.itemById("info").formattedText = msg
    except Exception as exc:                            # e.g. a half-typed equation
        inputs.itemById("info").formattedText = f"Check inputs: {exc}"


def _bbox_mm(body):
    box = body.boundingBox
    bmin = np.array([box.minPoint.x, box.minPoint.y, box.minPoint.z]) * CM
    bmax = np.array([box.maxPoint.x, box.maxPoint.y, box.maxPoint.z]) * CM
    return bmin, bmax


class InputChangedHandler(adsk.core.InputChangedEventHandler):
    def notify(self, args):
        try:
            inputs = args.inputs
            if args.input.id == "topology":
                inputs.itemById("equation").isVisible = args.input.selectedItem.name == "Custom"
            if args.input.id == "autores":
                inputs.itemById("res").isVisible = not args.input.value
            if args.input.id == "setby":
                mode = args.input.selectedItem.name
                inputs.itemById("density").isVisible = mode == SET_DENSITY
                inputs.itemById("material").isVisible = mode != SET_DENSITY
                inputs.itemById("target_E").isVisible = mode == SET_STIFFNESS
                for item_id in ("target_f", "tune", "calc", "compare"):
                    inputs.itemById(item_id).isVisible = mode == SET_FREQUENCY
                for item_id in ("load", "force", "direction", "maxdefl", "design"):
                    inputs.itemById(item_id).isVisible = mode == SET_LOAD
                for item_id in ("clamp", "minskin"):
                    inputs.itemById(item_id).isVisible = mode in (SET_FREQUENCY, SET_LOAD)
                inputs.itemById("skin").isVisible = mode in (SET_DENSITY, SET_STIFFNESS)
            if args.input.id in ("calc", "compare", "tune", "design"):
                try:
                    {"calc": _calculate_frequency, "compare": _compare_lattices,
                     "tune": _tune_lattice, "design": _design_for_load}[args.input.id](inputs)
                except InputProblem as exc:
                    inputs.itemById("info").formattedText = f"<b>{exc}</b>"
                    return
                except ImportError as exc:
                    _ui.progressBar.hide()
                    inputs.itemById("info").formattedText = (
                        f"<b>Frequency needs pyamg in the add-in's lib folder ({exc}). In Terminal: "
                        "cd ~/Documents/TPMSDesigner && ./setup_mac.sh 3.14 arm64</b>")
                    return
            _update_info(inputs)
        except Exception:
            _fail("input change")


class ExecuteHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        try:
            inputs = args.command.commandInputs
            mode = inputs.itemById("setby").selectedItem.name
            if (mode in (SET_FREQUENCY, SET_LOAD)
                    and (_freq["key"] is None or _freq["key"] != _frequency_key(inputs))):
                # OK clicked without designing first
                (_design_for_load if mode == SET_LOAD else _tune_lattice)(inputs)
            p = _read_inputs(inputs)
            body = adsk.fusion.BRepBody.cast(inputs.itemById("body").selection(0).entity)
            bmin, bmax = _bbox_mm(body)
            to_file = inputs.itemById("output").selectedItem.name == OUT_STL
            path = os.path.join(tempfile.gettempdir(), "tpms_lattice.stl")
            if to_file:                                   # ask where to save before the long build
                chooser = _ui.createFileDialog()
                chooser.title = "Save lattice as STL"
                chooser.filter = "STL files (*.stl)"
                chooser.initialFilename = f"{body.name}_lattice.stl"
                if chooser.showSave() != adsk.core.DialogResults.DialogOK:
                    return
                path = chooser.filename

            mesh = _build_in_background(p, _body_triangles_mm(body), bmin, bmax)
            if mesh is None:
                return                                    # cancelled
            verts, faces = mesh
            write_binary_stl(path, verts, faces)
            if to_file:
                _ui.messageBox(f"Saved {len(faces):,} triangles ({os.path.getsize(path) / 1e6:.0f} MB) "
                               f"to:\n{path}\n\nOpen it in your slicer. Units are millimetres.",
                               "TPMS Designer")
                return
            _import_mesh(body.parentComponent, path)
            body.isLightBulbOn = False                    # hide the original so the lattice shows
        except tc.GridTooLarge as exc:                    # a settings problem, not a bug
            _ui.progressBar.hide()
            _ui.messageBox(str(exc), "TPMS Designer: part too large for these settings")
        except InputProblem as exc:
            _ui.progressBar.hide()
            _ui.messageBox(str(exc), "TPMS Designer: check the settings")
        except Exception:
            _ui.progressBar.hide()
            _fail("lattice generation")


def _build_in_background(p, body_tris, bmin, bmax):
    """Build the lattice on a worker thread so Fusion stays responsive, with a progress
    window and a Cancel button. Returns (verts, faces), or None if cancelled."""
    result, stop = {}, threading.Event()

    def work():
        try:
            t = tc.solve_threshold(p["surface"], p["kind"], p["density"])
            result["mesh"] = tc.lattice_mesh(
                p["surface"], p["kind"], t, p["cell_mm"], bmin, bmax,
                voxels_per_cell=p["res"], tri_vertices=body_tris,
                skin_mm=p["skin_mm"], skin_near=p["skin_near"], should_stop=stop.is_set)
        except BaseException as exc:                      # handed back to the main thread
            result["error"] = exc

    _, counts = tc.grid_shape(bmin, bmax, p["cell_mm"], p["res"])
    expected = 5.0 + float(np.prod(counts)) * 6e-6        # rough seconds, for the progress bar
    dialog = None
    try:
        dialog = _ui.createProgressDialog()
        dialog.isCancelButtonShown = True
        dialog.show("TPMS Designer", "Building the lattice...", 0, 100, 0)
    except Exception:
        dialog = None                                     # no progress window: still build
    worker = threading.Thread(target=work, daemon=True)
    started = time.time()
    worker.start()
    while worker.is_alive():
        worker.join(0.2)
        if dialog is None:
            continue
        elapsed = time.time() - started
        try:
            dialog.progressValue = int(min(95, 100 * (1 - np.exp(-1.5 * elapsed / expected))))
            dialog.message = ("Stopping..." if stop.is_set() else
                              f"Building the lattice... {elapsed:.0f} s")
            adsk.doEvents()
            if dialog.wasCancelled:
                stop.set()
        except Exception:
            pass
    if dialog is not None:
        try:
            dialog.hide()
        except Exception:
            pass
    error = result.get("error")
    if isinstance(error, tc.Cancelled):
        return None
    if error is not None:
        raise error
    return result["mesh"]


def _import_mesh(comp, path):
    design = adsk.fusion.Design.cast(_app.activeProduct)
    units = adsk.fusion.MeshUnits.MillimeterMeshUnit
    if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
        base = comp.features.baseFeatures.add()        # parametric designs need a base feature
        base.startEdit()
        comp.meshBodies.add(path, units, base)
        base.finishEdit()
    else:
        comp.meshBodies.add(path, units)


# ---------------------------------------------------------------------------
# Add-in entry points
# ---------------------------------------------------------------------------
def run(context):
    global _app, _ui
    try:
        _app = adsk.core.Application.get()
        _ui = _app.userInterface
        if _IMPORT_ERROR and not _offer_setup():
            return                                     # declined or failed: stays switched off
        defs = _ui.commandDefinitions
        cmd_def = defs.itemById(CMD_ID) or defs.addButtonDefinition(
            CMD_ID, "TPMS Lattice", "Fill a body with a TPMS lattice at a target density")
        handler = CommandCreatedHandler()
        cmd_def.commandCreated.add(handler)
        _handlers.append(handler)
        panel = _ui.allToolbarPanels.itemById(PANEL_ID)
        if not panel.controls.itemById(CMD_ID):
            panel.controls.addCommand(cmd_def)
    except Exception:
        _fail("startup")


def stop(context):
    try:
        if not _ui or _IMPORT_ERROR:
            return
        panel = _ui.allToolbarPanels.itemById(PANEL_ID)
        ctrl = panel.controls.itemById(CMD_ID) if panel else None
        if ctrl:
            ctrl.deleteMe()
        cmd_def = _ui.commandDefinitions.itemById(CMD_ID)
        if cmd_def:
            cmd_def.deleteMe()
        _handlers.clear()
    except Exception:
        _fail("shutdown")
